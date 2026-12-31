"""Predict single and multiple missing parts from healthy landmark layouts."""

from dataclasses import dataclass

import numpy as np

from . import multi_vacancy as multi
from . import role_context, role_endpoint, role_texture
from .area_landmarks import learn_landmarks
from .data import load_normals
from .role_motion import foreground
from .role_sharpness import experiment
from .shared_completion import LayoutMemory
from .soft_layout import OccupancyNet, examples
from .vacancy import Vacancy


def prepare(root, seed):
    train = load_normals(root / "train/good")
    detector = learn_landmarks(train, seed, refine=True)

    def rows(images):
        return np.stack([np.column_stack(detector.locate(im)) for im in images])

    return detector, {
        "train": rows(train),
        "val": rows(load_normals(root / "validation/good")),
        "radius": float(getattr(detector, "radius", 3)),
    }


def observe(vacancy, memory, image, center):
    role = np.linalg.norm(memory.centers - center, axis=1).argmin()
    _, mask, values = vacancy.sample_at(image, center, role)
    return float(np.quantile(values, 0.95)), mask, role


@dataclass
class Layout:
    detector: object
    vacancy: Vacancy
    memory: LayoutMemory
    predict_center: object
    limit: float
    geometry: tuple
    context: list
    endpoint: object
    texture: dict
    joint: object
    limits: np.ndarray

    @classmethod
    def fit(cls, train, valid, prepared, sources, seed):
        detector, rows = prepared
        vacancy = Vacancy.learn(
            train, valid, rows["train"], rows["val"], rows["radius"], seed
        )
        if vacancy is None:
            return None
        memory = LayoutMemory.learn(rows["train"][:, :-1, :2])
        held = rows["val"][:, :-1, :2]
        predict, _ = experiment(
            sources, seed, OccupancyNet.transfer(sources, seed), memory, held
        )
        guesses = predict(held[:, :-1])["calibrated"]
        limit = min(
            observe(vacancy, memory, im, c)[0]
            for im, c in zip(valid, guesses, strict=True)
        )
        fields = foreground(train, vacancy)
        geometry = multi.geometry(memory, held, fields, train.shape[1:3])
        context = role_context.learn(vacancy, rows, fields, valid, seed)
        endpoint = role_endpoint.learn(train, valid, held, context, seed)
        texture = role_texture.learn(train, rows, vacancy, fields, context, seed)
        return cls(
            detector,
            vacancy,
            memory,
            predict,
            limit,
            geometry,
            context,
            endpoint,
            texture,
            multi.fit(memory, seed),
            multi.calibrate(vacancy, memory, valid, held),
        )

    def predict(self, image):
        owner, extra = self.geometry
        if image.shape != (*owner.shape, 3) or image.dtype != np.uint8:
            raise ValueError(
                "Expected a uint8 BGR photograph at the training resolution"
            )
        points, scores = self.detector.locate(image)
        visible = points[scores >= self.vacancy.threshold]
        missing = len(self.memory.centers) - len(visible)
        if missing <= 0:
            return np.zeros(owner.shape, bool)
        if missing > 1:
            return multi.propose(
                self.vacancy,
                self.memory,
                self.joint,
                self.geometry,
                self.limits,
                image,
                visible,
            )[-1]
        center = self.predict_center(visible[None])["calibrated"][0]
        score, local, role = observe(self.vacancy, self.memory, image, center)
        if score >= self.limit:
            return np.zeros(owner.shape, bool)
        mask = self.vacancy.project(owner.shape, center, local)
        mask = (mask & (owner == role)) | extra[role]
        mask = role_context.proposals(
            self.vacancy, self.context, image, visible, role, center, mask
        )[-1]
        scorer = self.endpoint if self.context[role][2] > 0.5 else None
        offset = role_endpoint.offsets(scorer, image, center, visible, mask)[-1]
        return role_texture.proposals(
            self.vacancy,
            self.texture,
            image,
            visible,
            role,
            center + np.rint(offset),
            role_endpoint.move(mask, offset),
        )[-1]


def fit_prepared(roots, prepared, seed, *, indices=None):
    if len(roots) != len(prepared):
        raise ValueError("Expected one prepared layout per collection")
    sets = [examples(rows["train"][:, :-1, :2]) for _, rows in prepared]
    if indices is None:
        indices = range(len(roots))
    else:
        indices = tuple(indices)
        if any(i < 0 or i >= len(roots) for i in indices):
            raise ValueError("Invalid transfer target")
    return [
        Layout.fit(
            load_normals(roots[i] / "train/good"),
            load_normals(roots[i] / "validation/good"),
            prepared[i],
            sets[:i] + sets[i + 1 :],
            seed,
        )
        for i in indices
    ]

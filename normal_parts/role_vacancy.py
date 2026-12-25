"""Project learned missing-part footprints using visible patch identities."""

from dataclasses import dataclass

import numpy as np

from .frame_offset import FrameOffset, coverage
from .layout_prediction import LayoutPrediction
from .role_completion import RoleCompletion, RolePolicy, patch_radius, patches
from .set_completion import hide_one
from .vacancy import Vacancy


def views(images, points, radius):
    return np.stack(
        [patches(im, p, radius) for im, p in zip(images, points, strict=True)]
    )


@dataclass
class RoleVacancy:
    vacancy: Vacancy
    policy: RolePolicy
    radius: int
    limits: dict
    frame: FrameOffset

    @classmethod
    def learn(cls, vacancy, train, rows, validation, held, radius, seed):
        points = rows[:, :-1, :2]
        width = patch_radius(points, radius, max(train.shape[1:3]))
        visual = RoleCompletion.fit(points, views(train, points, width), seed)
        coordinates = LayoutPrediction.fit(points, seed)
        if not np.allclose(visual.centers, vacancy.completion.centers.numpy()):
            raise ValueError("Footprint and visual roles differ")
        return cls.calibrate(
            vacancy,
            visual,
            coordinates,
            points,
            validation,
            held,
            width,
            FrameOffset.learn(train),
        )

    @classmethod
    def calibrate(
        cls, vacancy, visual, coordinates, points, validation, held, width, frame
    ):
        normal = held[:, :-1, :2]
        x, y = hide_one(normal)
        crops = hide_one(views(validation, normal, width))[0]
        error = float(
            np.sqrt(np.mean(np.sum((visual.predict(x, crops) - y) ** 2, axis=1)))
        )
        policy = RolePolicy.calibrate(coordinates, visual, points, normal, error)
        model = cls(vacancy, policy, width, {}, frame)
        for im, row in zip(validation, held, strict=True):
            for method, (_, _, score) in model.proposals(im, row).items():
                model.limits[method] = min(model.limits.get(method, np.inf), score)
        return model

    def registered(self, image, row):
        visible = row[None, :-2, :2]
        offset = self.frame.estimate(image)
        aligned = self.vacancy.completion.predict(visible - offset)[0]
        centers = self.vacancy.completion.centers.numpy()
        slot = np.linalg.norm(centers - aligned, axis=1).argmin()
        return aligned + offset, int(slot)

    def proposals(self, image, row):
        visible = row[None, :-2, :2]
        coords = self.policy.predict_coordinates(visible)[0]
        visual, index = self.policy.visual.locate(
            visible, patches(image, visible[0], self.radius)[None]
        )
        centers = self.vacancy.completion.centers.numpy()
        role = np.linalg.norm(centers - coords, axis=1).argmin()
        registered, slot = self.registered(image, row)
        result = {"fixed": self.vacancy.observe(image, row)}
        for label, center, identity in (
            ("registered", registered, slot),
            ("coordinates", coords, role),
            ("visual", visual[0], index[0]),
        ):
            _, mask, values = self.vacancy.sample_at(image, center, identity)
            result[label] = center, mask, float(np.quantile(values, 0.95))
        center, mask, score = result["registered"]
        # The optional coverage control abstains on partial footprints.
        if coverage(image.shape[:2], center, mask, self.vacancy.coords) < 0.9:
            score = 1.0
        result["covered"] = center, mask, score
        return result

    @property
    def selected(self):
        return "visual" if self.policy.use_visual else "coordinates"

    def candidate(self, row):
        return (row[:, 2] >= self.vacancy.threshold).sum() == len(
            self.vacancy.masks
        ) - 1

    def predict(self, image, row):
        if not self.candidate(row):
            return None
        center, mask, score = self.proposals(image, row)[self.selected]
        if score >= self.limits[self.selected]:
            return None
        return self.vacancy.project(image.shape[:2], center, mask)

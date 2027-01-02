"""Learn a stable material boundary and choose its coordinate system on healthy examples."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
from torch import nn

from . import shared_nested_motion as previous
from .shared_variants import Variants, register
from .site_fill import fit, infer


def crossing(rows, cut):
    runs = np.lib.stride_tricks.sliding_window_view(rows, 6, axis=-1).min(-1) >= cut
    return np.where(runs.any(-1), runs.argmax(-1), rows.shape[-1])


def offset(shift, rotation):
    return np.asarray(shift)[..., rotation % 2] * (1, -1, -1, 1)[rotation]


@dataclass
class Edge:
    rotation: int
    camera: bool
    cut: float
    spread: float
    base: int
    low: int
    high: int
    left: int
    right: int

    @classmethod
    def learn(cls, mass, shifts, rotation, camera):
        grid = np.rot90(mass, rotation, (1, 2))
        if grid.shape[1] < 6:
            return None
        rows = grid.sum(2)
        cut = 0.3 * np.median(rows, 0).max()
        if cut < 1:
            return None
        seen = crossing(rows, cut)
        if seen.min() < 2 or seen.max() >= rows.shape[1]:
            return None
        positions = seen - offset(shifts, rotation) if camera else seen
        base = int(np.median(positions))
        # Estimate visible width just inside the boundary, in registered coordinates.
        profile = np.mean(
            [a[y : y + 6] for a, y in zip(grid, seen, strict=True)], axis=(0, 1)
        )
        cols = np.flatnonzero(profile > 0.1)
        if not len(cols):
            return None
        return cls(
            rotation,
            camera,
            cut,
            float(positions.std()),
            base,
            int(positions.min()),
            int(positions.max()),
            int(cols[0]),
            int(cols[-1] + 1),
        )

    def predict(self, mass, shift, shape, margin=1):
        field = np.rot90(mass, self.rotation)
        end = int(crossing(field.sum(1), self.cut))
        if end == len(field):
            return None
        delta = int(offset(shift, self.rotation)) if self.camera else 0
        if self.low - margin <= end - delta <= self.high + margin:
            return None
        a, b = sorted((self.base + delta, end))
        mask = np.zeros_like(field, dtype="B")
        mask[max(0, a) : max(0, b), self.left : self.right] = 1
        restored = cv.warpAffine(
            np.rot90(mask, -self.rotation),
            np.float32([[1, 0, -shift[1]], [0, 1, -shift[0]]]),
            mass.shape[::-1],
            flags=cv.INTER_NEAREST,
        )
        return cv.resize(restored, shape[::-1], interpolation=cv.INTER_NEAREST) > 0


def gradients(image, axis):
    h, w = image.shape[:2]
    grid = cv.resize(image, (w // 4, h // 4), interpolation=cv.INTER_AREA)
    gray = cv.cvtColor(grid.astype("f"), cv.COLOR_BGR2GRAY)
    return cv.Sobel(gray, cv.CV_32F, axis, 1 - axis)


@dataclass
class Scene:
    axis: int
    template: np.ndarray
    pad: int
    limit: int

    @classmethod
    def learn(cls, images, valid, axis):
        samples = np.stack([gradients(im, axis) for im in images])
        # Favor edges that are strong and predictable across healthy views.
        weights = samples.mean(0) / (samples.std(0) + 10)
        pad = max(1, min(weights.shape) // 8)
        scene = cls(axis, weights[pad:-pad, pad:-pad].copy(), pad, 0)
        scene.limit = max(abs(scene.motion(im)) for im in [*images, *valid])
        return scene

    def motion(self, image):
        field = gradients(image, self.axis)
        scores = cv.matchTemplate(field, self.template, cv.TM_CCORR_NORMED)
        return cv.minMaxLoc(scores)[3][1 - self.axis] - self.pad


@dataclass
class Boundary:
    net: nn.Module
    aligned: Edge
    chosen: Edge
    scene: Scene | None = None

    @classmethod
    def learn(cls, images, valid, seed):
        model = Variants.learn(images, valid, seed)
        if model is None:
            return None
        healthy = [*images, *valid]
        x, shifts = zip(*(register(im) for im in healthy), strict=True)
        train = np.stack(x[: len(images)])
        means = np.stack(
            [train[model.labels == i].mean(0) for i in np.unique(model.labels)]
        )
        variation = means.std(0).max(2)
        net = fit(train, model.labels, variation, seed)
        mass = np.concatenate(
            [infer(net, np.stack(x[i : i + 12])).sum(-1) for i in range(0, len(x), 12)]
        )
        check = cls.select(net, mass, np.stack(shifts))
        if check is not None and check.chosen.camera:
            check.scene = Scene.learn(images, valid, check.chosen.rotation % 2)
        return check

    @classmethod
    def select(cls, net, mass, shifts):
        candidates = [
            e
            for r in range(4)
            for camera in (False, True)
            if (e := Edge.learn(mass, shifts, r, camera)) is not None
        ]
        if not candidates:
            return None
        aligned = min((e for e in candidates if not e.camera), key=lambda e: e.spread)
        chosen = min(candidates, key=lambda e: e.spread)
        if chosen.spread > 1.5:
            return None
        return cls(net, aligned, chosen)

    def options(self, image, prior):
        x, shift = register(image)
        mass = infer(self.net, x[None])[0].sum(-1)
        outputs = self.decide(mass, shift, prior)
        outputs["unguarded"] = outputs["joint"]
        if self.scene is not None and abs(self.scene.motion(image)) > self.scene.limit:
            outputs["joint"] = prior
        return outputs

    def decide(self, mass, shift, prior):
        outputs = dict.fromkeys(("prior", "aligned", "strict", "empty", "joint"), prior)
        for key, edge, margin in [
            ("aligned", self.aligned, 1),
            ("strict", self.chosen, 0),
            ("empty", self.chosen, 1),
        ]:
            region = edge.predict(mass, shift, prior.shape, margin)
            if region is None:
                continue
            if not prior.any():
                outputs[key] = region
            if key == "empty":
                width = (
                    (edge.right - edge.left)
                    * prior.shape[1 - edge.rotation % 2]
                    / mass.shape[1 - edge.rotation % 2]
                )
                if prior.sum() <= width:
                    outputs["joint"] = prior | region
        return outputs


@dataclass
class Inspector:
    base: previous.Inspector
    boundary: Boundary | None

    @classmethod
    def learn(cls, sources, images, valid, seed):
        return cls(
            previous.Inspector.learn(sources, images, valid, seed),
            Boundary.learn(images, valid, seed),
        )

    def predict(self, image):
        prior = self.base.predict(image)
        return (
            prior
            if self.boundary is None
            else self.boundary.options(image, prior)["joint"]
        )

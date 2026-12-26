"""Predict a path's attachment from its opposite end and normal local appearance."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np

from .attachment_path import learn_window
from .linked import basis, supports
from .strand import corridor, trace


@dataclass
class End:
    box: np.ndarray
    axis: np.ndarray
    normal: np.ndarray
    offset: float
    gap: float
    tip: np.ndarray
    color: np.ndarray
    path: np.ndarray

    def point(self, x, y):
        return self.box[:2] + self.axis * (self.box[2] / 2 + x) + self.normal * y

    @property
    def margin(self):
        return self.box[3] / 2 - abs(self.offset)


def observe(im, layout, radius):
    region = corridor(im, layout, 0)
    if region is None:
        return []
    left, patch, _, color = region
    d = patch.astype("f") - color.astype("f")
    intensity = d.mean(2)
    mask = (
        np.linalg.norm(d - intensity[..., None], axis=2)
        < np.linalg.norm(color - color.mean()) * 0.45
    ) & (abs(intensity) < 80)
    sample = trace((left, patch, mask, color), radius)
    if sample is None:
        return []
    path = sample[1]
    near = (
        (np.abs(np.arange(len(im))[:, None] - path) < 1.5 * radius)
        & mask
        & (np.linalg.norm(d, axis=2) < 75)
    )
    visible = np.flatnonzero(near.sum(0) >= max(1, radius - 1))
    if not visible.size:
        return []
    ends = []
    for j, box in enumerate(supports(im, *layout[:2])):
        u, v = basis(box)
        u *= 1 - 2 * j
        i = visible[-1] if j else visible[0]
        tip = np.array([left + i, path[i]])
        gap = (tip - box[:2]) @ u - box[2] / 2
        xy = np.stack([left + np.arange(len(path)), path], 1)[:: 1 - 2 * j]
        offset = np.median((xy[: round(2.5 * radius)] - box[:2]) @ v)
        ends.append(End(box, u, v, offset, gap, tip, color, xy))
    return ends


def positions(e, radius, examples):
    if examples is None:
        # Comparison using equally spaced shifts without matching normal positions.
        for shift in (0, -1, 1):
            offset = e.offset + shift * radius * 6
            if abs(offset) <= e.box[3] / 2:
                yield offset, shift == 0
        return
    candidates = examples[
        (abs(examples[:, 0] - e.box[3]) < 2 * radius)
        & (abs(examples[:, -1] - e.offset) > 4 * radius),
        -1,
    ]
    if len(candidates):
        yield e.offset, True
        yield candidates[np.argmin(abs(candidates + e.offset))], False


def patches(im, ends, radius, examples):
    y, x = np.mgrid[-1:1:24j, -1:0:64j]
    for e in ends:
        for offset, occupied in positions(e, radius, examples):
            grid = e.point(
                x[..., None] * (e.box[2] - 2 * radius) - 2 * radius,
                offset + y[..., None] * radius * 3,
            )
            yield cv.remap(im, grid.astype("f"), None, cv.INTER_LINEAR), occupied


def displacement(e, other, offset):
    start = e.point(0, offset)
    goal = other.point(0, other.offset)
    t = np.linspace(0, 1, len(e.path))[:, None]
    expected = start + (goal - start) * t
    return np.abs((expected - e.path) @ e.normal)


def context(e, other):
    return [e.box[3], other.box[3], other.offset, *e.color / 8]


@dataclass
class Junction:
    layout: tuple
    turn: int
    radius: int
    limits: dict
    examples: np.ndarray

    @classmethod
    def learn(cls, train, val, strand, seed, *, shifted=False):
        if strand is None:
            return None
        radius = strand.radius
        examples = []
        errors = []
        ends = []
        groups = []
        for images in (train, val):
            rows = []
            for image in images:
                im = np.rot90(image, strand.turn)
                pair = observe(im, strand.layout, radius)
                if not pair:
                    continue
                ends.extend(pair)
                rows.append((im, pair))
                if images is train:
                    for e, other in (pair, pair[::-1]):
                        examples.append([*context(e, other), e.offset])
                        error = displacement(e, other, e.offset)
                        errors.append(
                            np.interp(
                                np.linspace(0, 1, 64),
                                np.linspace(0, 1, len(error)),
                                error,
                            )
                        )
            groups.append(rows)
        if len(examples) < 32:
            return None
        examples = np.array(examples)
        groups = [
            [
                patch
                for im, pair in group
                for patch in patches(im, pair, radius, None if shifted else examples)
            ]
            for group in groups
        ]
        window = learn_window(*groups, seed)
        if window is None:
            return None
        limits = {
            "margin": int(np.floor(min(e.margin for e in ends))),
            "envelope": np.percentile(errors, 95, axis=0).tolist(),
            "gap": int(np.ceil(max(e.gap for e in ends))),
            "window": window.tolist(),
        }
        return cls(strand.layout, strand.turn, radius, limits, examples)

    def masks(self, image):
        im = np.rot90(image, self.turn)
        pair = observe(im, self.layout, self.radius)
        if not pair:
            return {}
        result = {}
        for e, other in (pair, pair[::-1]):
            side = e.margin < self.limits["margin"]
            if not side and e.gap <= self.limits["gap"]:
                continue
            dist = np.linalg.norm(self.examples[:, :-1] - context(e, other), axis=1)
            offset = np.median(self.examples[dist.argsort()[:9], -1])
            window = np.array(self.limits["window"])
            inside = e.point(
                (window[:, 0:1] - 1) * (e.box[2] - 2 * self.radius) - 2 * self.radius,
                offset + window[:, 1:2] * 6 * self.radius,
            )
            mark = np.zeros(im.shape[:2], np.uint8)
            cv.fillConvexPoly(mark, np.rint(inside).astype("i"), 1)
            start = e.point(0, offset)
            if side:
                error = displacement(e, other, offset)
                envelope = np.interp(
                    np.linspace(0, 1, len(error)),
                    np.linspace(0, 1, 64),
                    self.limits["envelope"],
                )
                crossed = np.flatnonzero(error <= envelope + self.radius)
                stop = int(crossed[0]) if crossed.size else len(error) - 1
                tip = e.point((window[:, 0].mean() - 1) * e.box[2], e.offset)
                points = np.vstack([tip, e.path[: stop + 1]])
                cv.polylines(
                    mark, [np.rint(points).astype("i")], False, 1, 2 * self.radius
                )
                cv.fillPoly(
                    mark,
                    [np.rint(np.vstack([start, e.path[: stop + 1]])).astype("i")],
                    1,
                )
            else:
                cv.line(
                    mark,
                    np.rint(start).astype("i"),
                    np.rint(e.tip).astype("i"),
                    1,
                    2 * self.radius,
                )
            key = "side" if side else "gap"
            result[key] = result.get(key, False) | np.rot90(mark > 0, -self.turn)
        return result


def choose(previous, pixels, available):
    """Preserve global relationship decisions and competing localized damage."""
    if 2 * previous >= pixels:
        return None
    if "matched" in available:
        return "matched"
    if "side" in available:
        return "side"
    if not previous and "gap" in available:
        return "gap"
    return None


@dataclass
class JunctionInspector:
    prior: object
    junction: Junction | None
    loose: object

    @property
    def route(self):
        return self.prior.route

    @classmethod
    def learn(cls, train, val, seed):
        from .loose_strand import LooseStrand
        from .strand import StrandInspector

        prior = StrandInspector.learn(train, val, seed)
        return cls(
            prior,
            Junction.learn(train, val, prior.strand, seed),
            LooseStrand.learn(train, val, prior.strand),
        )

    def predict(self, image):
        previous = self.prior.predict(image)
        available = {}
        if self.junction is not None:
            available.update(self.junction.masks(image))
        if self.loose is not None:
            available.update(self.loose.masks(image))
        key = choose(previous.sum(), previous.size, available)
        return available.get(key, previous)

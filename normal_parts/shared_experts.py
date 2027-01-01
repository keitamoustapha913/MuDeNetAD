"""Compare shared and role-specific surface scores on discovered inventories."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np

from . import shared_depth as previous
from . import shared_portions as portions
from . import shared_scars as scars


def groups(image, parts):
    """Reuse the inventory classifier without assuming an ordering of items."""
    for index, part in enumerate(parts):
        crops = scars.cuts(image, part)
        if not crops:
            continue
        sy, sx = np.array(image.shape[:2]) / part.region.shape
        points = [
            (part.radius, (b + side // 2) / sy - 0.5, (a + side // 2) / sx - 0.5)
            for a, b, side, _ in crops
        ]
        codes = portions.roles.probs(
            part.model, portions.descriptors(image, points)
        ).argmax(-1)
        for label in np.unique(codes):
            yield (
                (index, int(label)),
                [crops[j] for j in np.flatnonzero(codes == label)],
            )


def responses(shared, expert, profile, crops):
    common = previous.scores(shared, crops)
    local = previous.scores(expert, crops)
    for a, b in zip(common, local, strict=True):
        both = (a + b) * 0.5 * profile
        yield {
            "shared": cv.blur(a * profile, (5, 5)),
            "expert": cv.blur(b * profile, (5, 5)),
            "point": both,
            "complete": cv.blur(both, (5, 5)),
        }


@dataclass
class Experts:
    depth: previous.Depth
    nets: dict
    limits: dict
    samples: int

    @classmethod
    def learn(cls, depth, images, valid, seed):
        if depth is None or not len(valid):
            return None
        banks = {}
        for image in images:
            for role, crops in groups(image, depth.model.parts):
                banks.setdefault(role, []).extend(c[-1] for c in crops)
        if len(banks) < 2:
            return None
        nets = {role: scars.scartrain(bank, seed) for role, bank in banks.items()}
        result = cls(
            depth, nets, {key: {} for key in nets}, sum(map(len, banks.values()))
        )
        for im in [*images, *valid]:
            for role, _, row in result.fields(im):
                for key, m in row.items():
                    limits = result.limits[role]
                    limits[key] = max(limits.get(key, 0), float(m.max()))
        if any(not opts or min(opts.values()) <= 0 for opts in result.limits.values()):
            return None
        return result

    def fields(self, image):
        for role, crops in groups(image, self.depth.model.parts):
            if role in self.nets:
                rows = responses(
                    self.depth.model.net,
                    self.nets[role],
                    self.depth.profiles["network"],
                    crops,
                )
                for crop, row in zip(crops, rows, strict=True):
                    yield role, crop, row

    def options(self, image, prior):
        result = dict.fromkeys(
            ("prior", "shared", "expert", "point", "unbuffered", "complete"), prior
        )
        if prior.any():
            return result
        for role, (a, b, side, _), row in self.fields(image):
            for key in result:
                if key == "prior":
                    continue
                source = "complete" if key == "unbuffered" else key
                limit = self.limits[role][source]
                threshold = limit if key == "unbuffered" else 1.05 * limit
                patch = previous.outline(row[source], threshold, 0.5 * limit, side)
                if patch is not None:
                    if result[key] is prior:
                        result[key] = prior.copy()
                    result[key][b : b + side, a : a + side] |= patch
        return result


@dataclass
class Inspector:
    base: previous.Inspector
    experts: Experts | None

    @classmethod
    def learn(cls, sources, images, valid, seed):
        base = previous.Inspector.learn(sources, images, valid, seed)
        return cls(base, Experts.learn(base.depth, images, valid, seed))

    def predict(self, image):
        prior = self.base.predict(image)
        return (
            prior
            if self.experts is None
            else self.experts.options(image, prior)["complete"]
        )

"""Ask whether one apparent surplus candidate has an unfamiliar radial profile."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
from scipy.spatial import cKDTree

from . import data
from .site_contrast_inventory import examples
from .site_outer_match import reduced
from .site_pair_accounting import profiles
from .site_template_radius import radius

POLICIES = ("length_context", "reject_weak", "isolate_unfamiliar")


def features(z):
    """Discard angular phase so rotating a part preserves its descriptor."""
    gradient = np.diff(z, axis=-2)
    power = abs(np.fft.rfft(z, axis=-1)[..., 5:25, 1:17]).mean(-2) / z.shape[-1]
    return np.concatenate(
        [z.mean(-1), z.std(-1), abs(gradient).mean(-1), gradient.std(-1), power],
        axis=-1,
    )


@dataclass
class Reference:
    center: np.ndarray
    scale: np.ndarray
    tree: cKDTree
    limit: float

    @classmethod
    def fit(cls, train, valid):
        x = features(train)
        center = x.mean((0, 1))
        scale = x.std((0, 1)).clip(0.01)
        tree = cKDTree(((x - center) / scale).reshape(-1, x.shape[-1]))
        model = cls(center, scale, tree, np.inf)
        model.limit = model.score(valid).max()
        return model

    def score(self, z):
        x = (features(z) - self.center) / self.scale
        return self.tree.query(x, k=5)[0][..., -1]

    def predict(self, shape, candidates, z, cutoff, size):
        scores = self.score(z)
        unusual = np.flatnonzero(scores > self.limit)
        if len(unusual) != 1:
            return None, None
        confidence, x, y = candidates[unusual[0]]
        mask = np.zeros(shape, "B")
        if confidence <= cutoff:
            return mask > 0, mask > 0
        cv.circle(mask, (round(x), round(y)), size, 1, -1)
        return None, mask > 0


def bank(folder, template, count, reach):
    images = data.load_normals(folder)
    rows = examples([reduced(im) for im in images], template, count)[0]
    return np.stack(
        [
            profiles(im, row[:count, 1:], reach)
            for im, row in zip(images, rows, strict=True)
        ]
    )


def inspect(root, paths, evidence, surplus, areas, reference):
    pattern, rows, _ = evidence
    template, count, cutoff, _ = pattern
    active, original = surplus
    eligible = (areas > 0) & (areas == original) & (active.sum(1) == count + 1)
    if not eligible.any() or reference is None:
        return None
    reach = 3 * radius(reference.template)
    if not reach:
        return None
    model = Reference.fit(
        *(
            bank(root / folder, template, count, reach)
            for folder in ("train/good", "validation/good")
        )
    )
    updates = [(None, None)] * len(paths)
    for i in np.flatnonzero(eligible):
        image = data.read(paths[i])
        candidates = rows[i, active[i]]
        z = profiles(image, candidates[:, 1:], reach)
        updates[i] = model.predict(
            image.shape[:2], candidates, z, cutoff, 2 * (len(template) // 2)
        )
    return updates

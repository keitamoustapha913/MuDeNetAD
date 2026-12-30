"""Recheck apparent length changes against the rest of the learned inventory."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np

from . import data, extent_sets, peak_set
from . import site_contour_inventory as contours
from . import site_contrast_inventory as compact
from . import site_joint_residue as residue
from . import site_sector_completion as sectors
from .site_outer_match import reduced
from .site_template_radius import radius

POLICIES = ("both_sizes", "pair_only", "residual", "rim")


def coverage(shape, pair, points, unit):
    mask = np.zeros(shape, "B")
    for x, y in np.rint(points).astype(int):
        cv.circle(mask, (x, y), unit, 1, -1)
    for a, b in np.rint(pair).astype(int):
        cv.line(mask, tuple(a), tuple(b), 1, round(unit * 1.25))
    return mask


def profiles(image, points, r):
    gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
    return np.stack([sectors.radial(gray, x, y, r) for x, y in points])


def locate(image, sizes):
    return contours.locate(extent_sets.proposals(image), sizes)


def examples(images, rows, roi, sizes, unit):
    rng = np.random.default_rng(42)
    samples = []
    for image, points in zip(images, rows, strict=True):
        pair = locate(image, sizes)
        if pair is None:
            continue
        mask = coverage(image.shape[:2], pair, points, unit)
        x = residue.texture(image)
        outside = roi & (residue.distance(mask) > 10)
        inside = mask[::2, ::2] > 0
        if not outside.any() or not inside.any():
            continue
        for label, valid in enumerate((outside, inside)):
            z = x[valid]
            sample = z[rng.integers(len(z), size=384)]
            samples.append(np.column_stack([sample, np.full(384, label, "f")]))
    return samples


def remainder(net, image, roi, points, pair, unit):
    mask = coverage(image.shape[:2], pair, points, unit)
    return residue.residual(net, residue.texture(image), roi, mask)[0]


@dataclass
class Accounting:
    count: int
    unit: int
    sizes: list
    roi: np.ndarray
    net: tuple
    limit: float
    reach: int
    rim: tuple | None

    @classmethod
    def fit(cls, root, pattern, template, seed):
        t, k, cut, _ = pattern
        unit = len(t)
        reach = 3 * radius(template)
        train = data.load_normals(root / "train/good")
        valid = data.load_normals(root / "validation/good")
        sizes = extent_sets.modes([extent_sets.proposals(im) for im in train[::8]])
        if len(sizes) != 2 or not reach:
            return None
        rows, vrows = [
            compact.examples([reduced(im) for im in group], t, k)[0]
            for group in (train, valid)
        ]
        points = rows[:, :k, 1:]
        roi = peak_set.support(train.shape[1:3], points, 0)[::2, ::2]
        samples = examples(train[::8], points[::8], roi, sizes, unit)
        if not samples:
            return None
        net = residue.fit_samples(samples, seed)
        limits = []
        clean = []
        for im, row in zip(valid, vrows, strict=True):
            pair = locate(im, sizes)
            if pair is not None:
                limits.append(remainder(net, im, roi, row[:k, 1:], pair, unit))
            if row[k - 1, 0] > cut:
                clean.append(profiles(im, row[:k, 1:], reach))
        if len(limits) < len(valid) / 2:
            return None
        rim = None
        if len(clean) >= len(valid) / 2:
            bank = np.stack(
                [
                    profiles(im, pts, reach)
                    for im, pts in zip(train, points, strict=True)
                ]
            )
            rim = sectors.learn(
                bank, np.stack(clean), rows, seed, surplus_quantile=0.90
            )
        return cls(k, unit, sizes, roi, net, np.percentile(limits, 95), reach, rim)

    def predict(self, image, row, area, length_area):
        shape = image.shape[:2]
        points = row[: self.count, 1:]
        direct = checked = None
        if area and area == length_area:
            pair = locate(image, self.sizes)
            if pair is not None:
                direct = np.zeros(shape, bool)
                if (
                    remainder(self.net, image, self.roi, points, pair, self.unit)
                    <= self.limit
                ):
                    checked = direct
        final = checked
        if self.rim is not None and (not area or checked is not None):
            x = profiles(image, points, self.reach)
            prob = sectors.score(self.rim[0], x[None])[0]
            options = sectors.predict(shape, row, x, prob, self.rim, self.reach)
            final = options.get("deformation", checked)
        return direct, checked, final


def inspect(root, paths, reference, evidence, areas, seed):
    pattern, rows, lengths = evidence
    model = Accounting.fit(root, pattern, reference.template, seed)
    if model is not None:
        return (
            model.predict(data.read(path), row, area, original)
            for path, row, area, original in zip(
                paths, rows, areas, lengths, strict=True
            )
        )

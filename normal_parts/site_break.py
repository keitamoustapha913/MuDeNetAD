"""Reconstruct missing ends of repeated components from aligned healthy views."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np

from .site_stable_mass import bins

COVERAGE_FACTOR = 0.8


def directions(scale):
    angles = np.deg2rad(np.arange(0, 360, 3))
    u = np.stack([np.cos(angles), np.sin(angles)], 1) * scale
    return np.stack([u, u[:, ::-1] * [1, -1]], 2)


def extension(template, appearance):
    """Estimate the bright continuation beyond the aligned material silhouette."""
    if appearance is None or not template.any():
        return None
    end = np.flatnonzero(template.any(0))[-1] + 1
    tail = appearance[:, end:]
    if tail.shape[1] < 6:
        return None
    contrast = tail - np.median(tail, axis=0)
    profile = np.median(contrast, axis=1)
    peak = profile.argmax()
    if profile[peak] <= 0:
        return None
    active = contrast > profile[peak] / 2
    _, labels = cv.connectedComponents(active.astype("B"))
    label = np.bincount(labels[peak])[1:].argmax() + 1
    mask = np.zeros_like(template)
    mask[:, end:] = labels == label
    return mask


def sample(image, matrices, points):
    grid = matrices[:, :, :2] @ points.T + matrices[:, :, 2:]
    return cv.remap(
        image, grid.transpose(0, 2, 1).astype("f"), None, cv.INTER_LINEAR
    ).astype("f")


def weakest(image, mass, template, rotations):
    active = mass.weights[bins(image)] >= mass.threshold
    n, labels, stats, centers = cv.connectedComponentsWithStats(active.astype("B"))
    count = len(mass.typical)
    if n <= count or not count:
        return None
    ids = np.argsort(-stats[1:, 4])[:count] + 1
    points = np.argwhere(template)[:, ::-1]
    offsets = rotations @ (points - points.mean(0)).T
    best = None
    for i in ids[-3:]:
        grid = offsets + centers[i, :, None]
        mask = labels == i
        coverage = (
            cv.remap(
                mask.astype("f"),
                grid.transpose(0, 2, 1).astype("f"),
                None,
                cv.INTER_LINEAR,
            )
            .mean(1)
            .max()
        )
        if best is None or coverage < best[0]:
            best = coverage, mask
    return best


def site_support(cell, axis, template):
    """Allow registration uncertainty along the component's own direction."""
    widths = template.sum(0)
    shift = np.rint(axis * np.median(widths[widths > 0]) / 2).astype(int)
    valid = cell.copy()
    for dx, dy in (shift, -shift):
        valid |= cv.warpAffine(
            cell.astype("B"), np.float32([[1, 0, dx], [0, 1, dy]]), cell.shape[::-1]
        ).astype(bool)
    return valid


def complete(mask, image, fragment, tail, rotations, *, cell=None):
    template = fragment.template
    center = np.argwhere(mask).mean(0)[::-1]
    area = 0.8 * mask.sum() / fragment.scale**2
    gray = cv.cvtColor(cv.absdiff(image, fragment.background), cv.COLOR_BGR2GRAY)
    count = template.sum(0)
    y = int(np.median(np.where(tail)[0]))
    xs = np.flatnonzero(tail.any(0))
    path = np.column_stack([xs[2:], np.full(len(xs) - 2, y)])
    best = -np.inf
    result = None
    for keep_tail in (False, True):
        total = np.cumsum(count[::-1])[::-1] if keep_tail else np.cumsum(count)
        visible = template & (total - count / 2 <= area)
        if not visible.any() or visible.sum() == template.sum():
            continue
        points = np.argwhere(visible)[:, ::-1]
        offsets = center - rotations @ points.mean(0)
        matrices = np.concatenate([rotations, offsets[:, :, None]], 2)
        scores = sample(mask.astype("f"), matrices, points).mean(1)
        if keep_tail:
            contrast = sample(gray, matrices, path) - np.maximum(
                sample(gray, matrices, path + [0, 5]),
                sample(gray, matrices, path - [0, 5]),
            )
            weight = 0.3 if cell is None else 0.4
            scores += weight * contrast.clip(0, 80).mean(1) / 80
        j = scores.argmax()
        if scores[j] > best:
            best = scores[j]
            axis = rotations[j, :, 0]
            missing = template & ~visible
            if not keep_tail:
                missing |= tail
            result = (
                cv.warpAffine(missing.astype("f"), matrices[j], mask.shape[::-1]) > 0.5
            )
    if result is None or not result.any():
        return None
    result = cv.dilate(
        result.astype("B"), cv.getStructuringElement(cv.MORPH_ELLIPSE, (3, 3))
    ).astype(bool)
    if cell is not None:
        result &= site_support(cell, axis, template)
    return result


@dataclass
class BreakCheck:
    tail: np.ndarray
    rotations: np.ndarray
    limit: float

    @classmethod
    def learn(cls, fragment, mass, validation):
        tail = extension(fragment.template, fragment.appearance)
        if tail is None or tail.any(0).sum() < 6:
            return None
        rotations = directions(fragment.scale)
        scores = [
            res[0]
            for image in validation
            if (res := weakest(image, mass, fragment.template, rotations)) is not None
        ]
        if not scores:
            return None
        return cls(tail, rotations, COVERAGE_FACTOR * np.median(scores))

    def predict(self, fragment, mass, image):
        result = weakest(image, mass, fragment.template, self.rotations)
        if result is None or result[0] >= self.limit:
            return None
        return complete(result[1], image, fragment, self.tail, self.rotations)

    def review(self, fragment, mass, image, prior):
        """Revisit local warnings in the learned site of the weakest component."""
        if not 0 < prior.sum() < 2 * fragment.template.sum() * fragment.scale**2:
            return prior
        result = weakest(image, mass, fragment.template, self.rotations)
        if result is None or result[0] >= self.limit / COVERAGE_FACTOR:
            return prior
        coverage, mask = result
        if (prior & mask).sum() * 2 >= prior.sum():
            return prior
        label = np.bincount(mass.labels[mask]).argmax()
        candidate = complete(
            mask, image, fragment, self.tail, self.rotations, cell=mass.labels == label
        )
        if candidate is None or not (candidate & prior).any():
            return prior
        if coverage >= self.limit and (prior & candidate).sum() <= (prior & mask).sum():
            return prior
        return candidate

"""Learn patch compatibility across products and calibrate by recurring surface type."""

import cv2 as cv
import numpy as np

from .rind import features, field, fit, limits, project, proposals


def descriptor(image):
    return features(image, np.ones(image.shape[:2], bool))


def partition(stats, count=8):
    # Describe positions by recurring appearance, without supplying coordinates.
    rows = stats.reshape(-1, stats.shape[-1])
    z = (rows - rows.mean(0)) / np.maximum(rows.std(0), 0.01)
    # Deterministic farthest-point seeding and nearest-centroid updates.
    centers = [z[np.argmin((z * z).sum(1))]]
    dist = np.full(len(z), np.inf)
    for _ in range(count - 1):
        dist = np.minimum(dist, ((z - centers[-1]) ** 2).sum(1))
        if dist.max() == 0:
            break
        centers.append(z[dist.argmax()])
    for _ in range(20):
        d = np.stack([((z - c) ** 2).sum(1) for c in centers])
        ids = d.argmin(0)
        updated = [z[ids == i].mean(0) for i in np.unique(ids)]
        if np.array_equal(updated, centers):
            break
        centers = updated
    return np.unique(ids, return_inverse=True)[1].reshape(stats.shape[:2])


def summarize(grid):
    mean = sum(grid) / len(grid)
    sd = np.sqrt(np.maximum(0, sum(x * x for x in grid) / len(grid) - mean**2))
    return partition(np.dstack([mean, sd])), mean, sd


def sample(grid, sub):
    rng = np.random.default_rng(42)
    return np.concatenate([x[sub][rng.integers(sub.sum(), size=512)] for x in grid])


def discover(images):
    grid = [descriptor(im) for im in images]
    labels, _, _ = summarize(grid)
    return sample(grid, np.ones_like(labels, bool)), labels


def maxima(f, labels):
    peaks = np.zeros(labels.max() + 1, "f")
    np.maximum.at(peaks, labels.ravel(), f.ravel())
    return peaks


def calibrate(fields, labels):
    return np.max([maxima(f, labels) for f in fields], 0)


def candidates(f, labels, cut):
    # The same positive components supply the outlines for both scoring methods.
    _, cc = cv.connectedComponents(np.uint8(f > 0))
    opts = []
    for denom in (max(1.0, cut.max()), np.maximum(1.0, cut[labels])):
        score = f / denom
        y, x = np.unravel_index(score.argmax(), score.shape)
        opts.append((float(max(0, score[y, x])), cc == cc[y, x]))
    return opts


def focus(labels, mean, sd):
    # Prefer groups whose color varies between photos but is coherent within patches.
    contrast = (sd[:, :, :3] ** 2).mean(2)
    texture = (mean[:, :, 3:6] ** 2).mean(2)
    weights = np.bincount(labels.ravel(), weights=(contrast / (texture + 25)).ravel())
    return labels == weights.argmax(), weights


def focused_examples(images):
    grid = [descriptor(im) for im in images]
    labels, mean, sd = summarize(grid)
    sub, weights = focus(labels, mean, sd)
    return sample(grid, sub), sub, weights, np.bincount(labels.ravel())


def select_focus(values, cut, mode="confirmed", factor=0.9):
    if mode == "confirmed":
        strong = values[0] > factor * cut[0] or values[1] > factor * cut[1]
        return 2 if strong and values[2] > cut[2] else None
    j = ("peak", "average", "mass").index(mode)
    return j if values[j] > factor * cut[j] else None


class Focused:
    @classmethod
    def learn(cls, train, val, seeds):
        self = cls()
        rows, self.sub, _, _ = focused_examples(train[::4])
        self.nets = fit(rows, seeds, 16)
        self.cut = limits([[v for v, _ in self.options(im)] or [0] * 3 for im in val])
        return self

    def options(self, im):
        return proposals(field(self.nets, descriptor(im)), self.sub)

    def predict(self, im, prior):
        if prior.any():
            return prior
        opts = self.options(im)
        if not opts:
            return prior
        j = select_focus([v for v, _ in opts], self.cut)
        if j is None:
            return prior
        mask = project(np.ones_like(prior), opts[j][1], 4)
        trimmed, isolated = trim_options(im, mask)
        return trimmed if isolated else mask


def trim_options(im, mask):
    """Compare an isolated color change with the surrounding ring."""
    ring = (
        cv.dilate(
            np.uint8(mask), cv.getStructuringElement(cv.MORPH_ELLIPSE, (11, 11))
        ).astype(bool)
        & ~mask
    )
    if not mask.any() or not ring.any():
        return mask, False
    ref = np.median(im[ring], 0)
    delta = np.linalg.norm(im.astype("f") - ref, axis=2)
    d = np.uint8(np.clip(delta, 0, 255))
    threshold = cv.threshold(d[mask], 0, 1, cv.THRESH_OTSU)[0]
    n, labels, stats, _ = cv.connectedComponentsWithStats(
        np.uint8(mask & (d > threshold))
    )
    if n < 2:
        return mask, False
    best = labels == (1 + stats[1:, 4].argmax())
    isolated = threshold > max(
        np.percentile(delta[ring], 90), np.percentile(delta[mask], 75)
    )
    return best, bool(isolated)

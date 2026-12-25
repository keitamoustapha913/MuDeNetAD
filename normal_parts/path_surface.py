"""Follow a connected strip of neural texture evidence and inspect its color."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
from scipy.ndimage import median_filter
from scipy.spatial.distance import cdist


def follow(scores):
    """Maximize support along a path with bounded steps and a cost for motion."""
    score = scores[:, 0].copy()
    steps = []
    offsets = np.arange(-2, 3)[:, None]
    indices = np.clip(np.arange(len(score)) + offsets, 0, len(score) - 1)
    for col in scores.T[1:]:
        options = score[indices] - 0.10 * np.abs(offsets)
        best = np.argmax(options, axis=0)
        steps.append(indices[best, np.arange(len(score))])
        score = col + options[best, np.arange(len(score))]
    line = [score.argmax()]
    for step in reversed(steps):
        line.append(step[line[-1]])
    return np.array(line[::-1])


def observe(texture, gap, image, row):
    # Texture is estimated independently of the color model being checked.
    frame, _ = gap.sample(image, row)
    lo, hi = gap.span.bounds
    section = slice(lo, hi)
    mask = texture.predict(image, frame, gap, section=section)
    width = max(1, round(gap.width))
    score = cv.blur(mask.astype("f"), (1, width))
    line = follow(score)
    x = np.arange(lo, hi)
    y = line[None] + np.arange(-width // 4, width // 4 + 1)[:, None]
    grid = (
        frame.origin
        + x[:, None] * frame.axis / 160
        + (y[..., None] - frame.half) * frame.normal
    )
    rgb = cv.remap(image, np.float32(grid), None, cv.INTER_LINEAR).astype("f")
    z = np.median(rgb, axis=0)
    confidence = score[line, np.arange(len(x))]
    return frame, line, z, confidence, mask, rgb.transpose(1, 0, 2)


def features(obs, gap):
    """Pair each inner section with the median appearance of this path."""
    _, _, z, c, _, rgb = obs
    lo = gap.section.start - gap.span.bounds[0]
    hi = gap.section.stop - gap.span.bounds[0]
    med = np.median(z[lo:hi], 0)
    descriptors = np.concatenate(
        [np.broadcast_to(med, z.shape) * 2, rgb.reshape(len(z), -1)], axis=1
    )
    return med, float(c[lo:hi].mean()), descriptors[lo:hi]


@dataclass
class PathSurface:
    texture: object
    gap: object
    colors: np.ndarray
    sections: object
    limits: np.ndarray
    distances: tuple

    @classmethod
    def learn(cls, texture, gap, train, val, rows):
        from scipy.spatial import cKDTree

        def values(images, points):
            for im, row in zip(images, points, strict=True):
                yield features(observe(texture, gap, im, row), gap)

        data = list(values(train, rows["train"]))
        colors = np.stack([m for m, _, _ in data])
        sections = cKDTree(np.concatenate([v for _, _, v in data]))
        points = np.concatenate([rows["train"], rows["val"]])
        distance = np.linalg.norm(points[:, 0, :2] - points[:, 1, :2], axis=1)
        model = cls(
            texture,
            gap,
            colors,
            sections,
            None,
            (float(distance.min()), float(distance.max())),
        )
        scores = np.array(
            [[a, b, d.max()] for a, b, d in map(model.scores, values(val, rows["val"]))]
        )
        model.limits = np.array(
            [scores[:, 0].max(), scores[:, 1].min(), scores[:, 2].max()]
        )
        return model

    def scores(self, values):
        med, c, z = values
        d = self.sections.query(z)[0]
        return cdist(med[None], self.colors).min(), c, median_filter(d, 3)

    def supported(self, row):
        length = np.linalg.norm(row[0, :2] - row[1, :2])
        return bool(
            np.all(row[:2, 2] > 0) and self.distances[0] <= length <= self.distances[1]
        )

    def masks(self, image, row, prior):
        obs = observe(self.texture, self.gap, image, row)
        frame, line, _, _, mask, _ = obs
        color_error, confidence, errors = self.scores(features(obs, self.gap))
        gap = self.gap
        lo, hi = gap.span.bounds
        color_limit, minimum, section_limit = self.limits
        result = {
            key: prior
            for key in ("prior", "texture", "whole", "fill", "local", "sustained")
        }
        result["relaxed"] = prior
        strict = confidence * gap.width * len(errors) >= self.texture.threshold
        if prior.all() or (not strict and confidence < 0.8 * minimum):
            return result
        target = np.zeros((2 * frame.half + 1, 161), bool)
        strip = abs(np.arange(len(target))[:, None] - line) <= gap.width / 2
        if color_error > color_limit and np.all(errors > section_limit):
            target[:, lo:hi] = mask
            result["texture"] = frame.project(prior.shape, target)
            target[:, lo:hi] = strip
            path = frame.project(prior.shape, target)
            for k in ("whole", "fill", "local", "sustained"):
                result[k] = path
        elif (errors > section_limit).any() and color_error <= 2 * color_limit:
            bad = errors > section_limit
            target[:, gap.section] = (
                strip[:, gap.section.start - lo : gap.section.stop - lo] & bad
            )
            path = frame.project(prior.shape, target)
            result["local"] = path
            if not prior.any():
                result["fill"] = path
            if bad.sum() >= 3:
                result["sustained"] = path
        if confidence >= 0.8 * minimum:
            result["relaxed"] = result["sustained"]
        if not strict:
            for k in ("texture", "whole", "fill", "local", "sustained"):
                result[k] = prior
        return result

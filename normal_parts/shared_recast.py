"""Recover broad insertions and match added components across color changes."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch

from . import shared_flares as previous
from .shared_additions import Additions, inputs, tiles
from .shared_fragments import contrast


@torch.no_grad()
def proposal(model, image):
    batch = tiles(image, model.boxes)
    prob = model.net(inputs(batch, model.bg)).sigmoid()[:, 0].numpy()
    for j in prob.sum((1, 2)).argsort()[::-1]:
        crop = model.boxes[j]
        field = cv.resize(prob[j], image[crop].shape[1::-1])
        remaining = (
            (contrast(image[crop]) > model.parts.threshold) & (field < 0.25)
        ).sum()
        if remaining > 0.7 * model.parts.typical:
            margin = int(min(field.shape) * 0.1)
            kernel = np.ones((7, 7), "B")
            broad = cv.erode(field, kernel)[margin:-margin, margin:-margin]
            return float(broad.sum()), crop, field
    return 0.0, None, None


def templates(parts):
    body = (parts.body > 0).astype("f")
    n = len(body)
    shapes = []
    for deg in range(0, 360, 5):
        mat = cv.getRotationMatrix2D((n // 2, n // 2), deg, 2)
        mat[:, 2] += n - n // 2
        mask = cv.warpAffine(body, mat, (2 * n + 1, 2 * n + 1))
        x, y, w, h = cv.boundingRect((mask > 0.1).astype("B"))
        shapes.append((mask[y : y + h, x : x + w], mat, x, y))
    return shapes


def largest(mask):
    n, labels, stats, _ = cv.connectedComponentsWithStats(mask.astype("B"))
    if n <= 1:
        return None
    j = 1 + stats[1:, 4].argmax()
    return labels == j, stats[j]


def match(mask, shapes, typical):
    item = largest(mask)
    if item is None:
        return []
    region, (x, y, w, h, area) = item
    if not 0.5 * typical < area < 2.35 * typical:
        return []
    margin = max(max(t.shape) for t, *_ in shapes)
    v = cv.copyMakeBorder(
        region[y : y + h, x : x + w].astype("f"),
        margin,
        margin,
        margin,
        margin,
        cv.BORDER_CONSTANT,
    )
    opts = []
    for template, matrix, dx, dy in shapes:
        response = cv.matchTemplate(v, template, cv.TM_CCORR)
        _, score, _, (u, t) = cv.minMaxLoc(response)
        mat = matrix.copy()
        mat[:, 2] += [x + u - margin - dx, y + t - margin - dy]
        opts.append((float(2 * score / (area + template.sum())), mat))
    return opts


def evidence(im, xy, brightness, color):
    col = cv.remap(
        im, xy[:, 0].astype("f"), xy[:, 1].astype("f"), cv.INTER_LINEAR
    ).astype("f")
    return np.minimum(
        (col[:, :, 2] - 35) / brightness, (col[:, :, 2] - col[:, :, 0]) / color
    ).clip(0, 1)


def pose(opts, im, center, start, end):
    matrix = np.stack([m for _, m in opts])
    a = np.arange(start, end + 2)
    z = np.column_stack([a, np.full(len(a), center), np.ones(len(a))])
    line = evidence(im, matrix @ z.T, 38, 16).mean(1)
    score = np.array([v for v, _ in opts]) + 0.4 * line
    k = score.argmax()
    return matrix[k], score[k], line[k], opts[k][0]


def extension(im, mat, center, start, end):
    x = np.arange(start - 1, end + 3)
    lines = np.stack(
        [
            np.column_stack(
                [x, center + off + slope * (x - x[0]) / (x[-1] - x[0]), np.ones(len(x))]
            )
            for off in np.arange(-2, 2.1, 0.5)
            for slope in np.arange(-3, 3.1, 0.5)
        ]
    )
    xy = mat @ lines.transpose(0, 2, 1)
    line = evidence(im, xy, 55, 30)
    k = line[:, 2:].sum(1).argmax()
    a = np.zeros(im.shape[:2], "B")
    pts = np.rint(xy[k].T).astype("i")
    cv.line(a, tuple(pts[0]), tuple(pts[-1]), 1, 4)
    return a > 0


@dataclass
class Material:
    model: Additions
    limit: float
    bg: np.ndarray
    normal: np.ndarray
    shapes: list

    @classmethod
    def learn(cls, model, images, valid):
        if model is None or not len(images) or not len(valid):
            return None
        colors = images[:, ::4, ::4].reshape(-1, 3)
        bg = np.median(colors, 0)
        high = colors[np.ptp(colors, 1) > model.parts.threshold]
        if not len(high):
            return None
        direction = np.median(high, 0) - bg
        if not np.linalg.norm(direction):
            return None
        limit = max(proposal(model, im)[0] for im in [*images, *valid])
        return cls(
            model,
            limit,
            bg,
            direction / np.linalg.norm(direction),
            templates(model.parts),
        )

    def candidate(self, im, prior):
        parts = self.model.parts
        if not 0.5 * parts.typical < prior.sum() < 3 * parts.typical:
            return None
        r = max(self.model.boxes, key=lambda r: prior[r].sum())
        if (
            (contrast(im[r]) > parts.threshold) & ~prior[r]
        ).sum() < 0.65 * parts.typical:
            return None
        region, stats = largest(prior)
        if stats[4] < 0.44 * parts.typical:
            return None
        d = np.median(im[region], 0) - self.bg
        length = np.linalg.norm(d)
        if length < 8 or d @ self.normal > 0.94 * length:
            return None
        near = cv.dilate(region.astype("B"), np.ones((9, 9), "B")) > 0
        z = im[near] - self.bg
        dot = z @ (d / length)
        mask = np.zeros_like(prior)
        mask[near] = (dot > length * 0.4) & (dot > 0.83 * np.linalg.norm(z, axis=1))
        return mask

    def outline(self, image, prior):
        mask = self.candidate(image, prior)
        if mask is None:
            return prior
        parts = self.model.parts
        opts = match(mask, self.shapes, parts.typical)
        if not opts:
            return prior
        cols = np.where(parts.extension > 0)[1]
        axis = len(parts.body) // 2, cols.min(), cols.max()
        mat, score, signal, fit = pose(opts, image, *axis)
        if score < 1 or signal < 0.3 or fit < 0.75:
            return prior
        field = cv.warpAffine((parts.body > 0).astype("f"), mat, prior.shape[::-1])
        overlap = (field > 0.3) & mask
        if not overlap.any():
            return prior
        mean = np.median(image[overlap], 0) - self.bg
        length = np.linalg.norm(mean)
        if not length:
            return prior
        near = cv.dilate((field > 0.3).astype("B"), np.ones((11, 11), "B")) > 0
        v = image[near] - self.bg
        d = v @ (mean / length)
        out = field > 0.45
        out[near] |= (d > 0.2 * length) & (d > 0.85 * np.linalg.norm(v, axis=1))
        return out | extension(image, mat, *axis)

    def options(self, image, prior):
        result = dict.fromkeys(("prior", "broad", "shape", "complete"), prior)
        if prior.sum() <= 20:
            score, r, field = proposal(self.model, image)
            if score > self.limit:
                broad = prior.copy()
                broad[r] |= field > 0.25
                result["broad"] = result["complete"] = broad
        else:
            result["shape"] = result["complete"] = self.outline(image, prior)
        return result


@dataclass
class Inspector:
    base: previous.Inspector
    material: Material | None

    @classmethod
    def learn(cls, sources, images, valid, seed):
        base = previous.Inspector.learn(sources, images, valid, seed)
        return cls(base, Material.learn(base.base.base.additions, images, valid))

    def predict(self, image):
        prior = self.base.predict(image)
        return (
            prior
            if self.material is None
            else self.material.options(image, prior)["complete"]
        )

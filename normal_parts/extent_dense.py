"""Distill recurrent elongated outlines into a dense detector and aligned measurements."""

from types import SimpleNamespace

import cv2 as cv
import numpy as np
import torch

from .area_landmarks import AreaNet, thumbnail
from .extent_sets import crops, proposals
from .paired_direction import sample
from .paired_extent import train_from_labels


def teachers(image, sizes):
    r, origin, direction, x = crops(image, proposals(image), min(sizes))
    width = x[:, :, 5:9].mean((1, 2))
    forward = width > width[np.arange(len(x)) ^ 1]
    result = []
    for size in sizes:
        options = np.flatnonzero(forward & (abs(r[:, 0] - size) < min(sizes) * 0.055))
        if not len(options):
            return None
        a = origin[options]
        b = a + direction[options] * r[options, :1]

        def near(z):
            return np.linalg.norm(z[:, None] - z, axis=2) < 0.12 * min(sizes)

        agree = near(a) & near(b)
        cluster = agree[agree.sum(1).argmax()]
        if cluster.sum() < 3:
            return None
        start, end = np.median(a[cluster], 0), np.median(b[cluster], 0)
        result.append([start, end])
    result = np.array(result)
    if np.linalg.norm(result[0, 0] - result[1, 0]) < 0.36 * min(sizes):
        return None
    return result


def train(images, pairs, seed):
    starts, ends = pairs.transpose(2, 0, 1, 3)
    spans = np.linalg.norm(ends - starts, axis=2)
    unit = (ends - starts) / spans[..., None]
    scale = np.median(spans[:, 0]) / 6
    centers = starts + unit * scale * 0.65
    thumbs = np.stack([thumbnail(im) for im in images])
    ratio = np.array(thumbs.shape[1:3][::-1]) / np.array(images[0].shape[:2][::-1])
    rows = np.zeros((len(images), 3, 3))
    rows[:, :2, :2] = centers * ratio - 0.5
    rows[:, :2, 2] = scale * ratio.mean()
    detector = AreaNet.fit(thumbs, rows, SimpleNamespace(count=2), seed)
    angles = np.rad2deg(np.arctan2(unit[:, :, 1], unit[:, :, 0]))
    views = np.stack(
        [
            sample(im, c, scale, a[:, None], compact=False)[0][:, 0]
            for im, c, a in zip(images, centers, angles, strict=True)
        ]
    )
    compact = np.stack(
        [
            sample(im, c, scale, a[:, None])[0][:, 0]
            for im, c, a in zip(images, centers, angles, strict=True)
        ]
    )
    template = compact.mean((0, 1))
    template = (template + template[::-1]) / 2
    template -= template.mean(0)
    template = template.astype("f")
    expected = np.rint(5 + (np.median(spans, axis=0) / scale - 0.65) * 10).astype(int)
    target = (expected[0], 0, expected[1] - expected[0], 49)
    labels = np.tile(np.arange(2), (len(images), 1))
    endpoint = train_from_labels(
        views, target, labels, np.ones(len(images), bool), seed, steps=250
    )
    patterns = [
        cv.threshold(np.uint8(np.median(views[:, i], axis=0)), 0, 1, cv.THRESH_OTSU)[1]
        for i in range(2)
    ]
    return detector, template, endpoint, scale, patterns


@torch.no_grad()
def observe(image, model):
    detector, template, endpoint, scale, _ = model
    centers, scores = detector.candidates(image, 5)
    angles = np.broadcast_to(np.arange(0, 360, 3), (len(centers), 120))
    views = sample(image, centers, scale, angles)[0].astype("f")
    votes = np.einsum("ijkl,kl->ij", views, template)
    angle = votes.argmax(1) * 3
    aligned, grid = sample(image, centers, scale, angle[:, None], compact=False)
    return scores, measure(endpoint, aligned[:, 0]), grid[:, 0]


@torch.no_grad()
def measure(endpoint, crops):
    z = (
        endpoint(torch.from_numpy(crops[:, None]).float() / 128 - 1)[:, 0, 0]
        .numpy()
        .clip(-5, 5)
    )
    z[:, :12] = 0
    return z.cumsum(1).argmax(1) + 1


def calibrate(records):
    scores = np.stack([r[0] for r in records])
    observed = np.sort([r[1][:2] for r in records], axis=1)
    expected = np.rint(np.median(observed, axis=0)).astype(int)
    tol = max(3 * np.median(abs(observed - expected)), np.ptp(expected) * 0.25)
    return expected, float(tol), float(scores[:, 2].max())


def outline(shape, record, limits, patterns, *, extra=True):
    from .axis_balance import intervals

    expected, tol, threshold = limits
    scores, observed, grid = record
    out = np.zeros(shape, "uint8")

    def fill(i, lo, hi, top, bottom):
        lo, hi = np.clip([lo, hi], 0, grid.shape[2] - 1)
        corners = grid[i, [top, top, bottom, bottom], [lo, hi, hi, lo]]
        cv.fillConvexPoly(out, np.int32(np.rint(corners)), 1)

    if extra and scores[2] > threshold:
        group = abs(observed[:3, None] - expected).argmin(1)
        for i, k in enumerate(group):
            if (group == k).sum() < 2:
                continue
            contours = cv.findContours(
                patterns[k], cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE
            )[0]
            for contour in contours:
                u, v = contour[:, 0].T
                cv.fillPoly(out, [np.int32(np.rint(grid[i, v, u]))], 1)
    else:
        mid = int(np.mean(expected))
        y = np.where(patterns[-1][:, mid])[0]
        if len(y):
            for i, a, b in intervals(observed[:2], expected, tol):
                fill(i, a, b, int(y.min()), int(y.max()))
    return out.astype(bool)

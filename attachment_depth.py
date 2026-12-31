"""Find how far a link leaves a visible signal inside a healthy paired body."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch
from torch import nn

from partner_outline import (
    Partner,
    descriptor,
    ends,
    measure,
    rectangles,
    trace,
    train_pairs,
)


def profiles(images, model, bins=32):
    samples = []
    for image in images:
        im = image.swapaxes(0, 1) if model.axis else image
        cores = ends(im, model.cut)
        bodies = rectangles(im, model.bright)
        if len(cores) != 2 or len(bodies) != 2:
            continue
        result = measure(im, cores, model.cut)
        if result is None or result[1] is None:
            continue
        mask, rows, _ = result
        width = max(1, round(mask.sum() / mask.shape[1]))
        for side, (body, row) in enumerate(zip(bodies, rows, strict=True)):
            (x, y), _, _ = body
            w, h, _, _ = descriptor(body, cores[side], row, side)
            patch = cv.getRectSubPix(
                np.ascontiguousarray(im), (round(w), round(h)), (x, y)
            )
            if not side:
                patch = patch[:, ::-1]
            patch = cv.blur(patch, (1, width))
            samples.append(
                (
                    cv.resize(patch, (bins, bins), interpolation=cv.INTER_AREA),
                    h,
                    (row - y) / h + 0.5,
                )
            )
    return samples


def comparisons(samples):
    images, heights, offsets = zip(*samples, strict=True)
    heights = np.array(heights)
    n = len(images)
    if n < 4:
        raise ValueError("Too few candidate attachments")
    bins = len(images[0])
    rows = np.clip(np.floor(np.array(offsets) * bins).astype(int), 0, bins - 1)
    # Transfer plausible rows between similar sized bodies. Keep the image fixed.
    distances = abs(heights[:, None] - heights)
    np.fill_diagonal(distances, np.inf)
    neighbors = distances.argsort(1)[:, : round(np.sqrt(n))]
    ix = np.arange(n)
    x = np.stack(images).astype("f")
    real = x[ix, rows]
    alternatives = x[ix[:, None], rows[neighbors]]
    return real, alternatives


def fit_ranker(samples, seed):
    real, alternatives = comparisons(samples)
    mu = real.mean(0)
    scale = real.std(0).clip(1)

    def normalize(x):
        return torch.as_tensor((x - mu) / scale, dtype=torch.float32)

    pos = normalize(real)
    neg = normalize(alternatives)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        net = nn.Sequential(nn.Linear(3, 12), nn.SiLU(), nn.Linear(12, 1))
        optimizer = torch.optim.AdamW(net.parameters(), lr=0.025)
        idx = torch.arange(len(real))
        for _ in range(100):
            j = torch.randint(neg.shape[1], (len(real),))
            loss = nn.functional.softplus(net(neg[idx, j]) - net(pos)).mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

    @torch.no_grad()
    def score(held):
        a, b = comparisons(held)
        diff = net(normalize(a))[:, None, :, 0] - net(normalize(b))[..., 0]
        return torch.sigmoid(diff).mean((0, 1)).numpy()

    return score


def extent(scores):
    """Use the end of the strongest contiguous interval above the learned split."""
    signal = np.maximum(0, scores - 0.5)
    if not signal.any():
        return None
    scaled = np.rint(255 * signal / signal.max()).astype("B")
    cut = cv.threshold(scaled, 0, 1, cv.THRESH_OTSU)[0]
    starts, stops = (
        np.flatnonzero(np.diff(np.r_[False, scaled > cut, False])).reshape(-1, 2).T
    )
    start, stop = max(
        zip(starts, stops, strict=True), key=lambda run: signal[slice(*run)].sum()
    )
    return start / len(scores), stop / len(scores)


@dataclass
class Depth:
    model: Partner
    scores: np.ndarray
    interval: tuple
    predict: object
    rank: object

    @classmethod
    def fit(cls, train, seed):
        model = Partner.fit(train, seed)
        if model is None:
            return None
        # Both views from a given photograph stay in the same partition.
        held = np.arange(len(train)) % 4 == 0
        a = profiles(train[~held], model)
        b = profiles(train[held], model)
        if min(len(a), len(b)) < 4:
            return None
        rank = fit_ranker(a, seed)
        scores = rank(b)
        interval = extent(scores)
        if interval is None:
            return None
        pairs = model.pairs.copy()
        pairs[:, :, 2] = 0
        return cls(model, scores, interval, train_pairs(pairs, seed), rank)

    def options(self, image):
        model = self.model
        im = image.swapaxes(0, 1) if model.axis else image
        cores = ends(im, model.cut)
        bodies = rectangles(im, model.bright)
        if len(cores) != 1 or len(bodies) != 1:
            return {}
        side = int(bodies[0][0][0] > im.shape[1] / 2)
        link = trace(im, cores[0], side, model.gap, model.cut)
        if link is None:
            return {}
        row, x, y = link
        features = descriptor(bodies[0], cores[0], row, side)
        features[2] = 0
        w, h, _, dy = self.predict(features)
        yy, xx = np.ogrid[: im.shape[0], : im.shape[1]]
        options = {}
        for name, depth in [("center", 0.5), ("depth", self.interval[1])]:
            cx = x + (depth - 0.5) * w * (1 if side else -1)
            mask = (abs(xx - cx) <= w / 2) & (abs(yy - y - dy) <= h / 2)
            options[name] = mask.T if model.axis else mask
        return options

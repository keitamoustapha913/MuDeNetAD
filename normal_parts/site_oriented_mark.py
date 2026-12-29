"""Find long dark marks and distinguish them from gaps in normal material."""

from dataclasses import dataclass
from itertools import chain

import cv2 as cv
import numpy as np
import torch


def cores(parts, shape):
    for mask, _ in parts:
        region = cv.resize(
            mask.astype("B"), shape[::-1], interpolation=cv.INTER_NEAREST
        )
        core = cv.erode(region, np.ones((17, 17), "B"))
        if core.any():
            yield core


def candidates(im, regions):
    gray = cv.resize(
        cv.cvtColor(im, cv.COLOR_BGR2GRAY),
        None,
        fx=0.5,
        fy=0.5,
        interpolation=cv.INTER_AREA,
    ).astype("f")
    h, w = gray.shape
    # Keep every rotated corner and its 23-pixel neighborhood in view.
    side = int(np.ceil(np.hypot(w, h))) + 26
    shift = np.array([(side - w) // 2, (side - h) // 2])
    best = [(-np.inf, None, None) for _ in regions]
    for angle in range(0, 180, 5):
        mat = cv.getRotationMatrix2D((w / 2, h / 2), angle, 1)
        mat[:, 2] += shift
        a = cv.warpAffine(gray, mat, (side, side), borderMode=cv.BORDER_REFLECT)
        # A continuous dark center with lighter material on both sides.
        flank = np.minimum(np.roll(a, 3, axis=0), np.roll(a, -3, axis=0)) - a
        line = (
            160 - cv.dilate(a, np.ones((1, 23), "B")) + cv.blur(flank, (23, 1)) * 0.25
        )
        v = cv.warpAffine(
            line, mat, (w, h), flags=cv.WARP_INVERSE_MAP | cv.INTER_LINEAR
        )
        for i, m in enumerate(regions):
            _, score, _, xy = cv.minMaxLoc(v, mask=m)
            if score > best[i][0]:
                best[i] = (score, xy, angle)
    return best


def aligned(im, xy, angle):
    mat = cv.getRotationMatrix2D(tuple(2.0 * np.array(xy) + 0.5), float(angle), 1)
    mat[:, 2] += np.array([48, 16]) - 2 * np.array(xy) - 0.5
    return cv.warpAffine(im, mat, (96, 32)), mat


def features(a):
    yy, xx = np.mgrid[:32, :96]
    return np.dstack(
        [a.astype("f") / 127.5 - 1, (yy - 16) / 16, (xx - 48) / 48]
    ).astype("f")


@torch.random.fork_rng(devices=[])
def fit(train, regions, negatives, seed):
    rng = np.random.default_rng(seed)
    coords = np.argwhere(np.logical_or.reduce(regions))
    rows = []
    for _ in range(768):
        xy = coords[rng.integers(len(coords))][::-1]
        a, _ = aligned(train[rng.integers(len(train))], xy, rng.integers(180))
        mask = np.zeros(a.shape[:2], "B")
        p = (int(rng.integers(1, 28)), int(rng.integers(13, 20)))
        q = (int(rng.integers(69, 96)), int(rng.integers(13, 20)))
        cv.line(mask, p, q, 255, int(rng.integers(1, 8)), cv.LINE_AA)
        c = rng.uniform(5, 90) + rng.uniform(-15, 15, 3)
        a = a + (c - a) * cv.GaussianBlur(mask, (5, 5), 0.9)[
            ..., None
        ] / 255 * rng.uniform(0.65, 1)
        if rng.random() < 0.4:
            a = negatives[rng.integers(len(negatives))].astype("f") * rng.uniform(
                0.8, 1.2
            )
            if rng.random() < 0.5:
                a = a[:, ::-1]
            mask[:] = 0
        rows.append(np.dstack([features(a), mask / 255]))
    data = torch.tensor(np.stack(rows), dtype=torch.float32).permute(0, 3, 1, 2)
    torch.manual_seed(seed)
    nn = torch.nn
    net = nn.Sequential(
        nn.Conv2d(5, 12, 3, padding=1),
        nn.SiLU(),
        nn.Conv2d(12, 12, 3, padding=2, dilation=2),
        nn.SiLU(),
        nn.Conv2d(12, 12, 3, padding=4, dilation=4),
        nn.SiLU(),
        nn.Conv2d(12, 1, 3, padding=1),
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.004)
    for _ in range(300):
        a = data[torch.randint(len(data), (16,))]
        loss = nn.functional.binary_cross_entropy_with_logits(net(a[:, :5]), a[:, 5:])
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval()


@torch.no_grad()
def response(net, patch):
    x = torch.from_numpy(features(patch)).permute(2, 0, 1)[None]
    return net(x)[0, 0].sigmoid().numpy()


def strength(score, field):
    return float(score * field[13:20, 24:72].mean())


@dataclass
class OrientedMark:
    regions: list
    thresholds: np.ndarray
    limits: np.ndarray
    net: torch.nn.Module

    @classmethod
    def learn(cls, parts, train, validation, seed):
        if not len(train):
            return None
        h, w = train[0].shape[:2]
        regions = list(cores(parts, (round(h / 2), round(w / 2))))
        if not regions or min(h, w) < 96:
            return None
        rows = [candidates(im, regions) for im in chain(train, validation)]
        thresholds = np.percentile([[r[0] for r in row] for row in rows], 95, axis=0)
        patches = []
        negatives = []
        for j, (im, row) in enumerate(zip(chain(train, validation), rows, strict=True)):
            for i, (score, xy, angle) in enumerate(row):
                if score < thresholds[i]:
                    continue
                patch, _ = aligned(im, xy, angle)
                patches.append((i, score, patch))
                if j < len(train):
                    negatives.append(patch)
        if not negatives:
            return None
        net = fit(train, regions, negatives, seed)
        limits = np.zeros(len(regions))
        for i, score, patch in patches:
            limits[i] = max(limits[i], strength(score, response(net, patch)))
        return cls(regions, thresholds, limits, net)

    def predict(self, image, prior):
        if prior.any():
            return prior
        out = np.zeros_like(prior)
        for i, (score, xy, angle) in enumerate(candidates(image, self.regions)):
            if score < self.thresholds[i] or self.limits[i] <= 0:
                continue
            patch, mat = aligned(image, xy, angle)
            field = response(self.net, patch)
            if strength(score, field) > 1.25 * self.limits[i]:
                mapped = cv.warpAffine(
                    field, cv.invertAffineTransform(mat), prior.shape[::-1]
                )
                out |= mapped > 0.5
        return out

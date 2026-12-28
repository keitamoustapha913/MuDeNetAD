"""Find unusually long bright ridges in gaps between repeated objects."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch
from torch import nn


def ridges(image, region):
    gray = image.mean(2).astype("B")
    segments = cv.createLineSegmentDetector(cv.LSD_REFINE_NONE).detect(gray)[0]
    if segments is None:
        return []
    lines = segments.reshape(-1, 2, 2)
    lines = lines[np.linalg.norm(lines[:, 1] - lines[:, 0], axis=1) > 20]
    lines = lines[region[tuple(lines.mean(1).round().astype(int).T[::-1])]]
    if not len(lines):
        return []
    mid = np.linspace(lines[:, 0], lines[:, 1], 32, axis=1)
    delta = lines[:, 1] - lines[:, 0]
    length = np.linalg.norm(delta, axis=1)
    normal = delta[:, ::-1] * [1, -1] / length[:, None]
    pts = (
        mid[:, :, None, :]
        + np.arange(-10, 11)[None, None, :, None] * normal[:, None, None, :]
    )
    vals = cv.remap(image, pts.reshape(-1, 21, 2).astype("f"), None, cv.INTER_LINEAR)
    profile = vals.reshape(len(lines), 32, 21, 3).astype("f").mean(3)
    # A ridge should remain brighter than both flanks along most of its length.
    flank = np.maximum(profile[:, :, :5].mean(2), profile[:, :, -5:].mean(2))
    contrast = np.percentile(profile[:, :, 6:15].max(2) - flank, 10, axis=1)
    return [
        (line, (size, value))
        for line, size, value in zip(lines, length, contrast, strict=True)
        if value > 0
    ]


def fit(features, seed):
    a = np.asarray(features, dtype="f")
    scale = a.std(0).clip(1)
    x = torch.from_numpy(a / scale)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        net = nn.Sequential(nn.Linear(2, 8), nn.SiLU(), nn.Linear(8, 1))
        opt = torch.optim.AdamW(net.parameters(), lr=0.025)
        for _ in range(250):
            normal = x[torch.randint(len(x), (128,))]
            enhanced = normal + torch.rand_like(normal) * 4
            loss = nn.functional.softplus(
                torch.cat([net(normal), -net(enhanced)])
            ).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
    return net.eval(), scale


@torch.no_grad()
def strongest(rows, model):
    if not rows:
        return [(-np.inf, None)] * 2
    net, scale = model
    features = np.asarray([v for _, v in rows], dtype="f")
    scores = net(torch.from_numpy(features / scale)).flatten().numpy()
    return [
        (values[i], rows[i][0])
        for values in (features.prod(1), scores)
        for i in [values.argmax()]
    ]


@dataclass
class Glint:
    region: np.ndarray
    scale: int
    cut: float
    model: tuple
    limits: np.ndarray
    names = ("glint_product", "glint_learned")

    @classmethod
    def learn(cls, split, train, val, seed):
        if split is None or not len(train) or not len(val):
            return None
        region = split.region
        training = [ridges(im, region) for im in train]
        features = [v for row in training for _, v in row]
        if not features:
            return None
        model = fit(features, seed)
        limits = np.max(
            [
                [score for score, _ in strongest(ridges(im, region), model)]
                for im in val
            ],
            0,
        )
        if not np.isfinite(limits).all():
            return None
        for row in training:
            limits = np.maximum(limits, [score for score, _ in strongest(row, model)])
        values = np.concatenate([im[region][::8].min(1) for im in train])
        cut = cv.threshold(values, 0, 255, cv.THRESH_OTSU)[0]
        return cls(region, split.scale, cut, model, limits)

    def options(self, im, prior):
        if prior.any():
            return [prior] * len(self.names)
        out = []
        for (score, line), limit in zip(
            strongest(ridges(im, self.region), self.model), self.limits, strict=True
        ):
            if score <= limit:
                out.append(prior)
                continue
            band = np.zeros(prior.shape, "B")
            cv.line(band, *np.rint(line).astype("i"), 1, self.scale)
            out.append((band > 0) & self.region & (im.min(2) > self.cut))
        return out

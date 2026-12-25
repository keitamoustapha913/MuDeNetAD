"""Learn to rank disjoint activation regions by expected pixel overlap."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch
from torch import nn

from .spatial_response import extract


def peaks(score, limit=10):
    """Grow each local maximum down to half height, excluding earlier regions."""
    smooth = cv.GaussianBlur(score, (5, 5), 1)
    maxima = smooth == cv.dilate(smooth, np.ones((5, 5), "uint8"))
    used = np.zeros_like(maxima)
    for _ in range(limit):
        if not maxima.any():
            break
        idx = np.where(maxima, smooth, -np.inf).argmax()
        peak = smooth.flat[idx]
        active = (smooth > min(peak * 0.5, peak - 1e-5)) & ~used
        _, labels = cv.connectedComponents(np.uint8(active))
        mask = labels == labels.flat[idx]
        used |= mask
        maxima[mask] = False
        yield float(peak), mask


def proposals(model, profile, image):
    logits, hidden, _ = extract(model, image)
    score = profile.score(hidden)
    field = cv.resize(logits, score.shape[::-1], interpolation=cv.INTER_AREA)
    for peak, mask in peaks(score):
        y, x = np.where(mask)
        area = len(x)
        ring = cv.dilate(np.uint8(mask), np.ones((5, 5), "uint8")).astype(bool) & ~mask
        inside = field[mask]
        features = [
            peak,
            np.log(area),
            area / ((np.ptp(x) + 1) * (np.ptp(y) + 1)),
            score[mask].mean(),
            score[mask].std(),
            inside.max(),
            inside.mean(),
            inside.std(),
            score[ring].mean() if ring.any() else 0,
            field[ring].mean() if ring.any() else 0,
        ]
        full = cv.resize(
            np.uint8(mask), image.shape[1::-1], interpolation=cv.INTER_NEAREST
        )
        yield features, full.astype(bool)


@dataclass
class Ranker:
    net: nn.Module
    center: torch.Tensor
    scale: torch.Tensor

    @classmethod
    def fit(cls, examples, seed, steps=500):
        features, targets = zip(*examples, strict=True)
        x = torch.tensor(np.asarray(features), dtype=torch.float32)
        y = torch.tensor(targets, dtype=torch.float32)
        center, scale = x.mean(0), x.std(0, unbiased=False).clamp_min(1e-5)
        x = (x - center) / scale
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            net = nn.Sequential(
                nn.Linear(x.size(1), 24),
                nn.SiLU(),
                nn.Linear(24, 12),
                nn.SiLU(),
                nn.Linear(12, 1),
            )
            opt = torch.optim.AdamW(net.parameters(), lr=0.005)
            for _ in range(steps):
                idx = torch.randint(len(x), (256,))
                loss = nn.functional.binary_cross_entropy_with_logits(
                    net(x[idx]).flatten(), y[idx]
                )
                opt.zero_grad()
                loss.backward()
                opt.step()
        return cls(net.eval(), center, scale)

    @torch.no_grad()
    def scores(self, features):
        x = torch.tensor(np.asarray(features), dtype=torch.float32)
        return self.net((x - self.center) / self.scale).flatten().sigmoid().tolist()

    def candidates(self, model, profile, image):
        features, masks = zip(*proposals(model, profile, image), strict=True)
        return list(zip(features, masks, self.scores(features), strict=True))

    def predict(self, model, profile, image, limit, *, union=False):
        items = self.candidates(model, profile, image)
        if not union:
            items = [max(items, key=lambda row: row[2])]
        result = np.zeros(image.shape[:2], bool)
        for _, mask, score in items:
            if score > limit:
                result |= mask
        return result

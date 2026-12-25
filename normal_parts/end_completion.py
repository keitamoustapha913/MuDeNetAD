"""Predict a widened terminal footprint from the rest of an aligned component."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def contrast(tiles, channels):
    high, low, span = channels
    return (tiles[..., int(high)].astype("f") - tiles[..., int(low)]) / float(span)


def align(values):
    """Align the surviving central strip, as in the original chip detector."""
    x = np.arange(values.shape[2])
    edge = np.max(np.where((values[:, 16:25] > 0.5).sum(1) >= 5, x, -1), axis=1)
    indices = np.clip(x + edge[:, None, None] - 50, 0, len(x) - 1)
    return np.take_along_axis(values, indices, axis=2), edge


def visible(aligned):
    return np.stack(
        [cv.resize(t[:, :40], (20, 20), interpolation=cv.INTER_AREA) for t in aligned]
    ).reshape(len(aligned), -1)


def targets(aligned):
    material = aligned > 0.45
    width = material.sum(1)
    wider = width > 1.25 * np.median(width[:, 25:36], 1)[:, None]
    return material[:, :, 40:] & wider[:, None, 40:]


@dataclass
class EndCompletion:
    net: nn.Module
    average: np.ndarray
    samples: int

    @classmethod
    def fit(cls, values, seed, steps=500):
        aligned, edge = align(np.concatenate([values, values[:, :, ::-1]]))
        aligned = aligned[edge >= 40]
        if len(aligned) < 32:
            return None
        x = torch.from_numpy(visible(aligned)).float()
        y = torch.from_numpy(targets(aligned)).float()
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            net = nn.Sequential(
                nn.Linear(400, 64),
                nn.SiLU(),
                nn.Linear(64, 48),
                nn.SiLU(),
                nn.Linear(48, 41 * 21),
            )
            opt = torch.optim.AdamW(net.parameters(), lr=0.004)
            for _ in range(steps):
                ids = torch.randint(len(x), (128,))
                loss = F.binary_cross_entropy_with_logits(
                    net(x[ids]), y[ids].flatten(1)
                )
                opt.zero_grad()
                loss.backward()
                opt.step()
        return cls(net.eval(), y.mean(0).numpy(), len(x))

    @torch.no_grad()
    def predict(self, aligned):
        x = torch.from_numpy(visible(aligned)).float()
        return self.net(x).sigmoid().reshape(-1, 41, 21).numpy()

    def project(self, values, matrix, shape, *, average=False):
        aligned, edge = align(values[None])
        if edge[0] < 40:
            return None
        mat = matrix.copy()
        mat[0, 2] += 50 - edge[0] - 40
        field = self.average if average else self.predict(aligned)[0]
        mask = cv.warpAffine(field, cv.invertAffineTransform(mat), shape[::-1]) > 0.16
        return mask if mask.any() else None

"""Estimate local color distributions conditional on measured brightness."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch
from torch import nn


def observations(image):
    b, g, r = cv.split(cv.blur(image, (3, 3)).astype("f"))
    return g.astype(np.uint8), np.stack([b - g, r - g], 2)


def statistics(train):
    bins = np.zeros((256, 6), np.float64)
    for image in train:
        g, z = observations(image)
        a, b = z.reshape(-1, 2).T
        for i, col in enumerate((None, a, b, a * a, a * b, b * b)):
            bins[:, i] += np.bincount(g.ravel(), weights=col, minlength=256)
    sums = cv.boxFilter(
        bins, -1, (1, 9), normalize=False, borderType=cv.BORDER_CONSTANT
    )
    valid = np.flatnonzero(sums[:, 0] > 0)
    idx = valid[np.abs(np.arange(256)[:, None] - valid).argmin(1)]
    moments = sums[idx, 1:] / sums[idx, :1]
    mu = moments[:, :2]
    cov = moments[:, [2, 3, 3, 4]].reshape(-1, 2, 2) - mu[:, :, None] * mu[:, None, :]
    return mu, cov + np.eye(2) * 2


def smooth(mu, cov, seed):
    """Distill normal moments to a small shared brightness regression network."""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        model = nn.Sequential(
            nn.Linear(1, 32), nn.SiLU(), nn.Linear(32, 32), nn.SiLU(), nn.Linear(32, 5)
        )
        opt = torch.optim.AdamW(model.parameters(), lr=0.01)
        x = torch.linspace(-1, 1, 256)[:, None]
        factor = np.linalg.cholesky(cov)
        y = torch.tensor(
            np.column_stack((mu, factor[:, 0, 0], factor[:, 1, 0], factor[:, 1, 1])),
            dtype=torch.float32,
        )
        for _ in range(900):
            loss = (model(x) - y).square().mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        z = model(x).detach().numpy()
    factor[:, 0, 0] = z[:, 2].clip(1)
    factor[:, 1, 0] = z[:, 3]
    factor[:, 1, 1] = z[:, 4].clip(1)
    return z[:, :2], factor @ factor.transpose(0, 2, 1)


@dataclass
class ConditionalColor:
    mean: np.ndarray
    precision: np.ndarray
    limit: float
    thresholds: dict

    @classmethod
    def learn(cls, train, val, seed, *, neural=True):
        mu, cov = statistics(train)
        if neural:
            mu, cov = smooth(mu, cov, seed)
        model = cls(mu.astype("f"), np.linalg.inv(cov).astype("f"), 0.0, {})
        levels = []
        for image in val:
            d, _ = model.field(image)
            levels.append(d[::3, ::3].ravel())
            model.limit = max(model.limit, float(cv.blur(d, (11, 11)).max()))
        for key, q in [("wide", 0.99), ("tight", 0.999)]:
            model.thresholds[key] = float(np.quantile(np.concatenate(levels), q))
        return model

    def field(self, image):
        g, z = observations(image)
        residual = z - self.mean[g]
        squared = np.einsum("ijk,ijkl,ijl->ij", residual, self.precision[g], residual)
        return np.sqrt(squared.clip(0)), residual

    def masks(self, image, support=None):
        d, residual = self.field(image)
        peak = cv.blur(d, (11, 11))
        active = peak > self.limit
        blank = np.zeros_like(active)
        results = dict.fromkeys(
            ("wide", "tight", "direction", "supported", "relative"), blank
        )
        if support is None:
            support = np.ones_like(active)
        if not active.any():
            return results
        mean = residual[active].mean(0)
        aligned = (residual @ mean) > 0.5 * np.linalg.norm(
            residual, axis=2
        ) * np.linalg.norm(mean)
        for key, mask in [
            ("wide", d > self.thresholds["wide"]),
            ("tight", d > self.thresholds["tight"]),
            ("direction", aligned & (d > self.thresholds["wide"])),
        ]:
            _, labels = cv.connectedComponents(np.uint8(mask))
            keep = np.unique(labels[active])
            results[key] = np.isin(labels, keep[keep != 0])
        if (active & support).any():
            # A broad tail is appropriate for a weak tint, but extreme
            # departures can spill into otherwise normal nearby material.
            cut = max(self.thresholds["wide"], float(peak[support].max()) * 0.25)
            for name, threshold in (
                ("supported", self.thresholds["wide"]),
                ("relative", cut),
            ):
                _, labels = cv.connectedComponents(np.uint8(aligned & (d > threshold)))
                keep = np.unique(labels[active & support])
                results[name] = np.isin(labels, keep[keep != 0])
        return results

    def refine(self, image, prior, color):
        if not prior.any():
            return prior
        proposal = self.masks(image, color.predict(image))["supported"]
        return proposal if comparable(prior.sum(), proposal.sum()) else prior


def comparable(old, proposed):
    return old / 2 < proposed < 2 * old

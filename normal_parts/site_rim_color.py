"""Learn localized color shifts on the discovered rims of compact components."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .site_arc_gap import outline
from .site_partial_component import candidates


def ring(im, rows, radii):
    q = np.arange(128) * 2 * np.pi / 128
    r = np.arange(radii[0], radii[1] + 1)
    grid = (
        rows[:, None, None, 1:]
        + np.stack([np.cos(q), np.sin(q)], 1)[None, :, None, :] * r[None, None, :, None]
    )
    return (
        cv.remap(im, grid.reshape(-1, len(r), 2).astype("f"), None, cv.INTER_LINEAR)
        .reshape(len(rows), 128, len(r), 3)
        .astype("f")
    )


def sample(compact, images, radii):
    rows = np.stack(
        [candidates(compact, [im])[0][0, : compact.population.count] for im in images]
    )
    return rows, np.stack([ring(im, r, radii) for im, r in zip(images, rows)])


def colors(samples):
    x = samples.mean((-2, -3))
    return x[..., :2] - x[..., 2:]


def features(x):
    y = torch.tensor(x.mean(3)).float().flatten(0, 1)
    return torch.stack(
        [
            (y[:, :, 0] - y[:, :, 1]) / 16,
            (y[:, :, 2] - y[:, :, 1]) / 16,
            y.mean(2) / 128 - 1,
        ],
        1,
    )


def fit(train, seed):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        x = features(train)
        net = nn.Sequential(
            nn.Conv1d(3, 16, 5, padding=2, padding_mode="circular"),
            nn.SiLU(),
            nn.Conv1d(16, 16, 5, padding=8, dilation=4, padding_mode="circular"),
            nn.SiLU(),
            nn.Conv1d(16, 1, 5, padding=12, dilation=6, padding_mode="circular"),
        )
        opt = torch.optim.AdamW(net.parameters(), lr=0.004)
        for _ in range(400):
            clean = x[torch.randint(len(x), (32,))]
            dist = (
                (torch.arange(128) - torch.randint(128, (32, 1)) + 64) % 128 - 64
            ).abs()
            target = (dist < torch.randint(8, 80, (32, 1))).float()
            change = torch.randn(32, 2, 1)
            altered = clean.clone()
            altered[:, :2] += change * target[:, None]
            z = net(torch.cat([clean, altered]))[:, 0]
            loss = F.binary_cross_entropy_with_logits(
                z, torch.cat([torch.zeros_like(target), target])
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
        return net.eval()


@torch.no_grad()
def measure(samples, center, scale, net):
    distance = np.linalg.norm((colors(samples) - center) / scale, axis=-1)
    if net is None:
        return distance, np.ones((*distance.shape, 128))
    angles = (
        net(features(samples))[:, 0].sigmoid().reshape(*distance.shape, 128).numpy()
    )
    # The first and last angular bins are neighbors.
    peak = (sum(np.roll(angles, k, -1) for k in range(-16, 17)) / 33).max(-1)
    return distance * peak, angles


@dataclass
class RimColor:
    radii: tuple
    center: np.ndarray
    scale: np.ndarray
    net: nn.Module | None
    limit: float

    @classmethod
    def learn(cls, compact, arc, train, validation, seed, method):
        if not len(validation) or not len(train):
            return None
        _, a = sample(compact, train, arc.radii)
        _, b = sample(compact, validation, arc.radii)
        x = colors(a).reshape(-1, 2)
        center = np.median(x, axis=0)
        scale = np.maximum(np.abs(x - center).mean(0), 1e-6)
        net = fit(a, seed) if method == "learned" else None
        healthy = measure(a, center, scale, net)[0]
        held = measure(b, center, scale, net)[0]
        return cls(
            arc.radii,
            center,
            scale,
            net,
            float(max(held.max(), np.percentile(healthy, 99.5))),
        )

    def predict(self, compact, image, prior):
        rows, data = sample(compact, [image], self.radii)
        scores, angles = measure(data, self.center, self.scale, self.net)
        return self.review(rows[0], scores[0], angles[0], prior)

    def review(self, rows, scores, angles, prior):
        inner, outer = self.radii
        if 0 < prior.sum() < np.pi * outer**2:
            return prior
        scores = np.where(rows[:, 0] > 0, scores, -np.inf)
        i = scores.argmax()
        if scores[i] <= self.limit:
            return prior
        active = (angles[i] >= 0.5) | (angles[i].mean() > 0.5)
        mask = outline(
            prior.shape,
            rows[i, 1:],
            np.where(active, 1, -5),
            (max(0, inner - 2), outer + 2),
        )
        if not mask.any() or (prior.any() and not (prior & mask).any()):
            return prior
        return mask

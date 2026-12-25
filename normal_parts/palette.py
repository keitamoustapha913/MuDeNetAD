"""Discover repeatable regions from a self-supervised appearance vocabulary."""

import cv2 as cv
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from torch import nn

from .recurrence import RecurrenceNet


class PaletteNet(nn.Module):
    """Learn pixel labels shared by nearby colors under independent exposure changes."""

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(3, 24), nn.SiLU(), nn.Linear(24, 16), nn.SiLU(), nn.Linear(16, 8)
        )

    def forward(self, colors):
        return self.net(colors)

    @staticmethod
    def objective(colors, prob):
        # Maximizing mutual information rewards agreement without allowing
        # a constant label to win simply because it agrees everywhere.
        a, b = prob.unbind()
        joint = (a.T @ b + b.T @ a) / (2 * len(a))
        marginal = joint.sum(1)
        info = (
            joint * (torch.log(joint + 1e-8) - 2 * torch.log(marginal[:, None] + 1e-8))
        ).sum()
        # Restore the original colors from the soft labels. Emphasize chroma
        # so the background illumination does not consume all the labels.
        val = colors.flatten(0, 1)
        val = val + 4 * (val - val.mean(1, keepdim=True))
        z = prob.flatten(0, 1)
        palette = z.T @ val / z.sum(0)[:, None].clamp_min(0.01)
        return -info + 10 * ((val - z @ palette) ** 2).mean()

    @classmethod
    def learn(cls, images, seed):
        rng = np.random.default_rng(seed)
        torch.manual_seed(seed)
        pairs = []
        for im in images:
            h, w = im.shape[:2]
            y = rng.integers(h, size=4096)
            x = rng.integers(w, size=4096)
            dy, dx = rng.normal(size=(2, len(y))) * 0.012 * min(h, w)
            other = im[
                np.clip(y + dy, 0, h - 1).astype(int),
                np.clip(x + dx, 0, w - 1).astype(int),
            ]
            pairs.append(np.stack([im[y, x], other]))
        data = torch.tensor(np.concatenate(pairs, 1), dtype=torch.float32) / 255
        model = cls()
        opt = torch.optim.AdamW(model.parameters(), lr=0.01)
        for _ in range(600):
            inp = data[:, torch.randint(data.size(1), (1024,))]
            noisy = (
                inp * (0.75 + 0.5 * torch.rand(2, 1024, 1))
                + torch.randn_like(inp) * 0.01
            )
            loss = model.objective(inp, model(noisy).softmax(-1))
            opt.zero_grad()
            loss.backward()
            opt.step()
        return model.eval()

    @torch.no_grad()
    def lookup(self):
        # Evaluate once per five-bit color instead of once per pixel.
        levels = 32
        cube = np.indices((levels,) * 3).reshape(3, -1).T
        colors = torch.tensor((cube + 0.5) / levels, dtype=torch.float32)
        return self(colors).argmax(1).numpy().astype("uint8")

    def encode(self, images):
        lut = self.lookup()
        return np.stack([lookup_labels(im, lut) for im in images])


def lookup_labels(im, lut):
    b, g, r = cv.split(im.astype("int32") // 8)
    return lut[(b * 32 + g) * 32 + r]


def recurring_centers(rows):
    """Original exact-count rule, retained as a comparison in recurrence_check."""
    counts = np.bincount([len(c) for c in rows])
    k = counts.argmax()
    if k < 2 or counts[k] < 0.94 * len(rows):
        return None
    pts = np.stack([c for c in rows if len(c) == k])
    centers = pts[0].copy()
    for _ in range(8):
        assigned = np.stack(
            [c[linear_sum_assignment(cdist(centers, c))[1]] for c in pts]
        )
        centers = assigned.mean(0)
    distances = cdist(centers, centers)
    np.fill_diagonal(distances, np.inf)
    jitter = np.linalg.norm(assigned - centers, axis=2) / distances.min(1).clip(1)
    if np.quantile(jitter, 0.95) < 0.55:
        return centers
    return None


def regions(mask, window):
    active = cv.blur(np.float32(mask), (window, window)) > 0.55 if window > 1 else mask
    _, _, stats, centers = cv.connectedComponentsWithStats(np.uint8(active))
    keep = stats[1:, 4] > 0.0008 * mask.size
    return centers[1:][keep], stats[1:, 4][keep]


def proposals(labels):
    """Yield per-view point detections for each palette class and scale."""
    for label in np.unique(labels):
        masks = labels == label
        if not 0.005 < masks.mean() < 0.4:
            continue
        for fraction in (0, 0.03, 0.07):
            window = round(min(labels.shape[1:]) * fraction) | 1
            rows = [regions(mask, window)[0] for mask in masks]
            yield label, window, rows


def choose(candidates, model):
    """Rank layouts by the number of instances weighted by reliability."""
    best = None
    highest = 0.0
    for label, window, rows in candidates:
        if model is None:
            centers = recurring_centers(rows)
            if centers is None:
                continue
            confidence = 1.0
        else:
            result = model.evaluate(rows)
            if result is None:
                continue
            centers, confidence = result
        score = len(centers) * confidence
        if confidence > 0.5 and score > highest:
            best = int(label), window, centers, rows
            highest = score
    return best


def discover(labels, seed=42):
    best = choose(proposals(labels), RecurrenceNet.learn(seed))
    if best is None:
        return None
    label, _, centers, _ = best
    return centers, labels == label

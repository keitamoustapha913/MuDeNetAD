"""Learn normal dark details from local color and patch reconstruction."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch
from scipy.spatial import cKDTree


def ring(q):
    """Mean over an 11 by 11 window excluding its central 5 by 5."""
    return (cv.blur(q, (11, 11)) * 121 - cv.blur(q, (5, 5)) * 25) / 96


def patches(image):
    rows = []
    for scale in (2, 4, 8):
        if min(image.shape[:2]) < 11 * scale:
            continue
        a = cv.resize(
            image, None, fx=1 / scale, fy=1 / scale, interpolation=cv.INTER_AREA
        )
        light = a.max(2).astype("f")
        mean = ring(light)
        dev = np.sqrt(np.maximum(ring(light * light) - mean * mean, 0))
        score = (mean - 0.5 * (light + cv.blur(light, (3, 3)))) / (30 + dev)
        score[:5] = score[-5:] = score[:, :5] = score[:, -5:] = 0
        y, x = np.where(
            (score == cv.dilate(score, np.ones((7, 7), "uint8"))) & (score > 0)
        )
        for j in np.argsort(-score[y, x])[:20]:
            u, v = x[j], y[j]
            rows.append(
                (scale, u, v, score[v, u], a[v - 5 : v + 6, u - 5 : u + 6].copy())
            )
    return rows


def features(rows):
    a = np.array([r[-1] for r in rows], dtype="f")
    light = a.max(3)
    outer = (light.sum((1, 2)) - light[:, 3:8, 3:8].sum((1, 2))) / 96
    center = light[:, 5, 5]
    strength = (
        np.array([r[3] for r in rows])
        * np.maximum(0, outer - center)
        / 255
        * (1 - center.astype(float) / 255)
    )
    a /= 255
    colors = np.column_stack(
        [a[:, 4:7, 4:7].mean((1, 2)), (a.sum((1, 2)) - a[:, 3:8, 3:8].sum((1, 2))) / 96]
    )
    return torch.from_numpy(a.reshape(len(a), -1)), colors, strength


def fit(x, seed):
    nn = torch.nn
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        net = nn.Sequential(
            nn.Linear(363, 64),
            nn.SiLU(),
            nn.Linear(64, 12),
            nn.SiLU(),
            nn.Linear(12, 64),
            nn.SiLU(),
            nn.Linear(64, 363),
        )
        opt = torch.optim.AdamW(net.parameters(), lr=0.004)
        for _ in range(12):
            for ids in torch.randperm(len(x)).split(256):
                b = x[ids]
                loss = (net(b) - b).square().mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
    return net.eval()


@torch.no_grad()
def scores(net, x, distance, strength):
    error = torch.cat(
        [
            (net(b) - b)
            .view(-1, 11, 11, 3)[:, 4:7, 4:7]
            .square()
            .mean((1, 2, 3))
            .sqrt()
            for b in x.split(256)
        ]
    ).numpy()
    control = distance * strength
    return np.column_stack([control, control * np.sqrt(error)])


def outline(image, row):
    scale, x, y, _, patch = row
    light = patch.max(2).astype(float)
    outside = (light.sum() - light[3:8, 3:8].sum()) / 96
    cut = (outside + light[5, 5]) / 2
    left, top = (x - 5) * scale, (y - 5) * scale
    window = image[top : top + 11 * scale, left : left + 11 * scale].max(2)
    _, labels = cv.connectedComponents((window < cut).astype("uint8"))
    center = slice(5 * scale, 6 * scale)
    ids = labels[center, center]
    mask = np.zeros(image.shape[:2], bool)
    if ids.any():
        label = np.bincount(ids[ids > 0]).argmax()
        mask[top : top + len(window), left : left + window.shape[1]] = labels == label
    return mask


@dataclass
class DarkDetail:
    net: torch.nn.Module
    tree: cKDTree
    limits: np.ndarray
    names = ("dark_color", "dark_reconstruction", "dark_agreement")

    @classmethod
    def learn(cls, train, val, seed):
        rows = []
        folds = []
        for images, training in ((train, True), (val, False)):
            for i, image in enumerate(images):
                group = patches(image)
                rows.extend(group)
                folds.extend([i % 5 if training else -1] * len(group))
        folds = np.asarray(folds)
        n = int((folds >= 0).sum())
        if any(((folds >= 0) & (folds != i)).sum() < 3 for i in range(5)):
            return None
        x, colors, strength = features(rows)
        distances = np.empty(len(rows))
        tree = cKDTree(colors[:n])
        for i in range(-1, 5):
            reference = (
                tree if i == -1 else cKDTree(colors[(folds >= 0) & (folds != i)])
            )
            distances[folds == i] = reference.query(colors[folds == i], k=3)[0].mean(1)
        net = fit(x[:n], seed)
        limits = scores(net, x, distances, strength).max(0).clip(min=1e-10)
        return cls(net, tree, limits)

    def options(self, image, prior):
        keep = [prior] * len(self.names)
        if prior.any():
            return keep
        rows = patches(image)
        if not rows:
            return keep
        x, colors, strength = features(rows)
        distance = self.tree.query(colors, k=3)[0].mean(1)
        ratios = scores(self.net, x, distance, strength) / self.limits
        return [
            outline(image, rows[r.argmax()]) if r.max() > 1 else prior
            for r in (ratios[:, 0], ratios[:, 1], ratios.min(1))
        ]

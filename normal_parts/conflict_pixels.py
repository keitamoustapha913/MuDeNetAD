"""Find variant-dependent pixels in the scene and in landmark coordinates."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from torch import nn

from .context_views import collect, features, observe
from .data import silhouette
from .discovery import feature_modes
from .view_scale import StableView


def fit_pixels(images, labels, seed):
    """Predict a normal context class from one pixel and its location."""
    n, h, w, _ = images.shape
    rng = np.random.default_rng(seed)
    y = rng.integers(h, size=(n, 1536))
    x = rng.integers(w, size=y.shape)
    colors = images[np.arange(n)[:, None], y, x]
    values = torch.FloatTensor(
        np.concatenate(
            [
                colors / 127.5 - 1,
                (x / w * 2 - 1)[..., None],
                (y / h * 2 - 1)[..., None],
            ],
            axis=-1,
        )
    ).reshape(-1, 5)
    targets = torch.LongTensor(labels).repeat_interleave(y.shape[1])
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        model = nn.Sequential(
            nn.Linear(5, 48),
            nn.SiLU(),
            nn.Linear(48, 48),
            nn.SiLU(),
            nn.Linear(48, len(np.unique(labels))),
        )
        opt = torch.optim.AdamW(model.parameters(), lr=0.01)
        for _ in range(800):
            ix = torch.randint(len(values), (2048,))
            loss = nn.functional.cross_entropy(model(values[ix]), targets[ix])
            opt.zero_grad()
            loss.backward()
            opt.step()
    return model.eval()


@torch.no_grad()
def posterior(model, image, label):
    h, w = image.shape[:2]
    y, x = np.mgrid[:h, :w]
    data = torch.FloatTensor(
        np.dstack([image / 127.5 - 1, x / w * 2 - 1, y / h * 2 - 1])
    )
    return torch.cat(
        [model(row).softmax(-1)[..., label] for row in data.split(32)]
    ).numpy()


def ordered(centers, points):
    return np.rint(points[linear_sum_assignment(cdist(centers, points))[1]]).astype(int)


def partition(values):
    return cv.threshold(np.uint8(values), 0, 1, cv.THRESH_OTSU)[1].astype(bool)


def templates(images, rows, labels, centers, r):
    """Separate the central material from its surroundings and measure class variation."""
    counts = np.bincount(labels)
    sums = np.zeros((len(counts), len(centers), 2 * r, 2 * r, 3), "f")
    for image, row, label in zip(images, rows, labels, strict=True):
        for j, (x, y) in enumerate(ordered(centers, row)):
            sums[label, j] += cv.getRectSubPix(
                image, (2 * r, 2 * r), (float(x) - 0.5, float(y) - 0.5)
            )
    means = sums / counts[:, None, None, None, None]
    masks = []
    for brightness, effect in zip(
        means.mean((0, 4)), means.std(0).mean(-1), strict=True
    ):
        light = partition(brightness)
        central = np.s_[r // 2 : r + r // 2, r // 2 : r + r // 2]
        material = light == (light[central].mean() >= 0.5)
        masks.append((material, partition(effect)))
    return masks


@dataclass
class ConflictPixels:
    centers: np.ndarray
    radius: int
    modes: np.ndarray
    links: dict
    pixels: nn.Module
    masks: list

    @classmethod
    def learn(cls, inventory, train, validation, decision, seed):
        centers = np.asarray(decision["centers"])
        r = round(inventory.radius)

        def points(images):
            return np.stack(
                [inventory.model.locate(im)[0][: len(centers)] for im in images]
            )

        rows = points(train)
        x, z = collect(train, rows, centers, r)
        v, a = collect(validation, points(validation), centers, r)
        labels = feature_modes(z, seed)
        modes = np.stack([z[labels == j].mean(0) for j in np.unique(labels)])
        expected = cdist(a, modes).argmin(1)
        links = {}
        for j in decision["links"]:
            net = StableView.fit(
                features(x)[:, j], labels, features(v)[:, j], expected, seed
            )
            if net is not None:
                links[j] = net
        if not links:
            return None
        return cls(
            centers,
            r,
            modes,
            links,
            fit_pixels(train, labels, seed),
            templates(train, rows, labels, centers, r),
        )

    def predict(self, image, points, original):
        r = self.radius
        h, w = image.shape[:2]
        if points.shape != self.centers.shape or not np.isfinite(points).all():
            return None
        pts = ordered(self.centers, points)
        if (pts < r).any() or (pts > [w - r, h - r]).any():
            return None
        patches, z = observe(image, pts, r)
        label = cdist(z[None], self.modes).argmin()
        x = features(patches[None])
        conflicts = {
            j for j, net in self.links.items() if net.classify(x[:, j])[0] != label
        }
        if not conflicts:
            return None
        scores = posterior(self.pixels, image, label)
        cell = max(1, round(max(h, w) / 96))
        strong = cv.blur(scores, (cell, cell)) > 0.6
        pad = 2 * round(r / 8) + 1
        mask = (cv.dilate(np.uint8(strong), np.ones((pad, pad), "uint8")) > 0) & (
            silhouette(image) > 0.5
        )
        for j, (u, v) in enumerate(pts):
            part = mask[v - r : v + r, u - r : u + r]
            material, change = self.masks[j]
            if j in conflicts:
                # The moving component already has a separately registered map.
                part.fill(False)
            else:
                part &= ~material | change
        return supported(mask, original)


def supported(mask, original):
    """Only extend the existing conflict into connected context evidence."""
    count, labels = cv.connectedComponents(np.uint8(mask))
    keep = np.bincount(labels[original], minlength=count) > 0
    keep[0] = False
    return keep[labels] if keep.any() else None

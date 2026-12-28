"""Learn where dim extra parts occur from simulated overlays on normal images."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from . import site_dim_mask
from .extent_dense import teachers
from .extent_sets import modes, proposals
from .paired_direction import sample
from .periodic_response import response
from .site_inventory_edges import interior


def aligned(image, pair):
    starts, ends = pair.transpose(1, 0, 2)
    delta = ends - starts
    scale = np.linalg.norm(delta[0]) / 6
    centers = starts + delta / np.linalg.norm(delta, axis=1)[:, None] * scale * 0.65
    angles = np.rad2deg(np.arctan2(delta[:, 1], delta[:, 0]))
    return sample(image, centers, scale, angles[:, None], compact=False)[0][:, 0]


def bank(images, sizes):
    return [aligned(im, p) for im in images if (p := teachers(im, sizes)) is not None]


def overlays(images, parts, span, region, seed, opacity=None):
    rng = np.random.default_rng(seed)
    coords = np.argwhere(region)
    for index, image in enumerate(images):
        j, k = rng.integers(len(parts)), index % 2
        angle = rng.random() * np.pi * 2
        y, x = coords[rng.integers(len(coords))]
        axis = np.array([np.cos(angle), np.sin(angle)])
        side = np.array([-axis[1], axis[0]])
        # Aligned crops sample twice as far along the axis as across it.
        origin = [x, y] - axis * span.limits[0][k] - side * 24
        matrix = np.stack([axis * 2, side, origin], 1)
        shape = image.shape[1::-1]
        mask = cv.warpAffine(span.dense[-1][k].astype("f"), matrix, shape)
        fg = cv.warpAffine(parts[j][k], matrix, shape, borderMode=cv.BORDER_REPLICATE)
        weight = rng.uniform(0.15, 0.55) if opacity is None else opacity
        new = image + weight * (fg[..., None].astype("f") - image) * mask[..., None]
        yield new.clip(0, 255).astype("B"), mask


def describe(image, mask):
    """Compare brightness and local detail inside the proposal and around it."""
    gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY).astype("f")
    detail = np.abs(gray - cv.blur(gray, (5, 5)))
    ring = cv.dilate(mask.astype("B"), np.ones((17, 17), "B")).astype(bool) & ~mask
    if not mask.any() or not ring.any():
        return None
    x = np.stack([gray, detail], 2)
    a, b = x[mask], x[ring]
    return np.concatenate(
        [
            [len(a)],
            a.mean(0),
            a.std(0),
            np.percentile(a, [5, 95], axis=0).flatten(),
            b.mean(0),
            b.std(0),
        ]
    )


def fit(rows, targets, seed):
    x = torch.tensor(np.stack(rows), dtype=torch.float32)
    y = torch.tensor(targets, dtype=torch.float32)
    mu = x.mean(0)
    sd = x.std(0).clamp(min=0.01)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        net = nn.Sequential(
            nn.Linear(x.shape[1], 16),
            nn.SiLU(),
            nn.Linear(16, 8),
            nn.SiLU(),
            nn.Linear(8, 1),
        )
        opt = torch.optim.AdamW(net.parameters(), lr=0.005)
        for _ in range(150):
            logits = net((x - mu) / sd).flatten()
            loss = F.binary_cross_entropy_with_logits(logits, y)
            opt.zero_grad()
            loss.backward()
            opt.step()
    return net.eval(), mu, sd


@dataclass
class DimSpan:
    box: tuple
    ceiling: float
    classifier: tuple
    limit: float = 0.0
    segmenter: tuple | None = None

    @classmethod
    def learn(cls, model, train, validation, seed, dim_mask=False):
        if model.span is None or not len(train) or not len(validation):
            return None
        region = interior(model.compact, 4)
        box = cv.boundingRect(np.uint8(region))
        x, y, w, h = box
        if min(w, h) <= 64:
            return None
        sizes = modes([proposals(im) for im in train[::8]])
        if len(sizes) != 2:
            return None
        parts = bank(train, sizes)
        if not parts:
            return None
        ceiling = float(
            np.percentile(
                np.stack(
                    [
                        cv.cvtColor(im, cv.COLOR_BGR2GRAY)[y : y + h : 4, x : x + w : 4]
                        for im in train
                    ]
                ),
                98,
            )
        )
        rows, targets = [], []
        generated = overlays(train, parts, model.span, region, seed)
        for normal, (changed, truth) in zip(train, generated, strict=True):
            for image, target in ((normal, None), (changed, truth)):
                _, mask = response(image, box, ceiling)
                if mask is None or (row := describe(image, mask)) is None:
                    continue
                rows.append(row)
                targets.append(
                    0.0 if target is None else float((target[mask] > 0.5).mean())
                )
        if len(rows) < 2 or not any(targets):
            return None
        review = cls(box, ceiling, fit(rows, targets, seed))
        review.limit = max(review.measure(im)[0] for im in validation)
        if dim_mask and review.limit > 0:
            review.segmenter = site_dim_mask.learn(
                train, validation, parts, model.span.dense[-1], seed
            )
        return review if review.limit > 0 else None

    @torch.no_grad()
    def measure(self, image):
        strength, mask = response(image, self.box, self.ceiling)
        if mask is None or (row := describe(image, mask)) is None:
            return 0.0, None
        net, mu, sd = self.classifier
        features = torch.tensor(row, dtype=torch.float32)
        coverage = net((features - mu) / sd).sigmoid().item()
        return strength * coverage, mask

    def predict(self, image, prior):
        if prior.any():
            return prior
        score, mask = self.measure(image)
        return mask if score > self.limit else prior

    def complete(self, image, mask):
        if self.segmenter is None or mask.sum() < 2:
            return mask
        net, threshold = self.segmenter
        return mask | (site_dim_mask.probability(net, image, mask) > threshold)

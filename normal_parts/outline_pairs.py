"""Learn to rank pairs of unusual outlines from normal cut-and-paste examples."""

import cv2 as cv
import numpy as np
import torch
from torch import nn

from .closed_edges import contours, observe


def paste(image, rng):
    """Move a normal outline to a new location and simulate lighting and shadow."""
    shapes = list(contours(image))
    if not shapes:
        return None
    shape = shapes[rng.integers(len(shapes))]
    x, y, w, h = cv.boundingRect(shape)
    ratio = rng.uniform(0.8, 2)
    a, b = np.maximum(3, np.rint([w * ratio, h * ratio]).astype(int))
    height, width = image.shape[:2]
    if a >= width or b >= height:
        return None
    left, top = rng.integers([width - a, height - b])
    patch = cv.resize(image[y : y + h, x : x + w], (a, b)).astype("f")
    cut = np.zeros((h, w), "uint8")
    cv.drawContours(cut, [shape], 0, 1, -1, offset=(-x, -y))
    mask = np.zeros((height, width), "uint8")
    mask[top : top + b, left : left + a] = cv.resize(
        cut, (a, b), interpolation=cv.INTER_NEAREST
    )
    shadow = cv.warpAffine(
        mask.astype("f"),
        np.float32([[1, 0, rng.uniform(-6, 6)], [0, 1, rng.uniform(-6, 6)]]),
        (width, height),
    )
    edited = image * (
        1 - rng.uniform(0, 0.55) * cv.GaussianBlur(shadow, (0, 0), 2)[:, :, None]
    )
    color = (patch * rng.uniform(0.65, 1.35) + rng.normal(0, 20, 3)).clip(0, 255)
    target = edited[top : top + b, left : left + a]
    keep = mask[top : top + b, left : left + a] > 0
    target[keep] = color[keep]
    return np.uint8(cv.GaussianBlur(edited, (3, 3), 0.6)), mask.astype(bool)


def candidates(memory, image):
    regions, x = observe(image)
    if not regions:
        return []
    # Any actual training neighbor inside the raw limit rules out novelty.
    # An approximate lookup can miss that neighbor. All survivors still get
    # both exact searches, so the approximation cannot create an alarm.
    possible = np.flatnonzero(memory.raw.query(x, eps=3)[0] > memory.limits[0])
    if not len(possible):
        return []
    strength = np.zeros(len(x))
    strength[possible] = (memory.distances(x[possible]) / memory.limits).min(1)
    result = []
    for i in np.argsort(-strength, kind="stable"):
        if strength[i] <= 1:
            break
        mask = np.zeros(image.shape[:2], "uint8")
        cv.drawContours(mask, regions, int(i), 1, -1)
        result.append((mask.astype(bool), x[i], float(strength[i])))
    return result


def describe(items):
    """Compare every companion to the most unusual contour in both orders."""
    features = []
    for j in range(1, len(items)):
        (a, x, s), (b, y, t) = items[0], items[j]
        area, other = a.sum(), b.sum()
        shared = (a & b).sum()
        for p, q, u, v, score, alt in [
            (area, other, x, y, s, t),
            (other, area, y, x, t, s),
        ]:
            features.append(
                [
                    shared / p,
                    shared / q,
                    p / (p + q),
                    np.log(score),
                    np.log(alt),
                    *np.abs(u - v).reshape(4, 6).mean(1) / 100,
                ]
            )
    return np.float32(features).reshape(-1, 9)


def indices(n):
    """The first mask in each pair is always the strongest proposal."""
    return [i for j in range(1, n) for i in (0, j)]


def training(rows):
    x, y = [], []
    for truth, counts, features, _ in rows.values():
        for i, row in zip(indices(len(counts)), features, strict=True):
            hit, area = counts[i]
            x.append(row)
            y.append(2 * hit / (truth + area))
    if not x:
        raise ValueError("No paired training examples")
    return torch.tensor(x, dtype=torch.float32), torch.tensor(y, dtype=torch.float32)


class OutlineRanker(nn.Module):
    """Estimate the overlap of a candidate with a pasted object."""

    def __init__(self, geometry=True):
        super().__init__()
        self.geometry = geometry
        self.net = nn.Sequential(
            nn.Linear(9 if geometry else 6, 16), nn.SiLU(), nn.Linear(16, 1)
        )

    def forward(self, x):
        return self.net(x if self.geometry else x[:, 3:]).squeeze(1).sigmoid()

    @classmethod
    def fit(cls, sets, seed, *, geometry=True, steps=600, pairwise=False):
        if pairwise and not geometry:
            raise ValueError("Pairwise control uses all nine features")
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            net = cls(geometry)
            optimizer = torch.optim.AdamW(net.parameters(), lr=0.01)
            for i in range(steps):
                x, y = sets[i % len(sets)]
                if pairwise:
                    # Each pair occurs in both orders. Weight mistakes by lost Dice.
                    idx = torch.randint(len(y) // 2, (64,))
                    a, b = x[::2][idx], x[1::2][idx]
                    d = y[::2][idx] - y[1::2][idx]
                    margin = (net.net(a) - net.net(b)).flatten()
                    loss = (nn.functional.softplus(-d.sign() * margin) * d.abs()).mean()
                else:
                    idx = torch.randint(len(y), (64,))
                    loss = (net(x[idx]) - y[idx]).square().mean()
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
        return net.eval()

    @torch.no_grad()
    def choose(self, features):
        if not len(features):
            return None
        values = self(torch.as_tensor(features, dtype=torch.float32))
        i = int(values.argmax())
        return i // 2 + 1 if i % 2 else 0

    def predict(self, memory, image):
        items = candidates(memory, image)
        i = self.choose(describe(items))
        return items[i][0] if i is not None else None


def fit_shared(normal_records, seed=42):
    """Fit from synthetic training rows alone, one collection per product."""
    sets = [
        training(rows)
        for rows in normal_records
        if any(row[2] for row in rows.values())
    ]
    if not sets:
        raise ValueError("No training products with pairs")
    return OutlineRanker.fit(sets, seed)


class RankedEdgeDetector:
    """Check empty masks with a shared scorer and the target's normal memory."""

    def __init__(self, prior, memory, ranker):
        self.prior = prior
        self.memory = memory
        self.ranker = ranker

    @classmethod
    def learn(cls, train, val, ranker, seed=42):
        from .closed_edges import EdgeMemory
        from .landmark_band import BandDetector

        return cls(
            BandDetector.learn(train, val, seed), EdgeMemory.learn(train, val), ranker
        )

    def predict(self, image):
        before = self.prior.predict(image)
        if before.any() or self.memory is None:
            return before
        proposal = self.ranker.predict(self.memory, image)
        return before if proposal is None else proposal

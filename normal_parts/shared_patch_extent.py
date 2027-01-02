"""Learn how far unusual measurements extend from simulated material transfers."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch
from torch import nn

from .shared_patch_transfer import Reference, maps
from .shared_patch_variation import scale


def transfer(patch, other, rng):
    """Relocate an elliptical group of healthy measurements within the collection."""
    h, w = patch.shape[:2]
    center = tuple(map(int, rng.integers([w, h])))
    axes = tuple(map(int, rng.integers(3, max(4, min(h, w) // 4), 2)))
    mask = np.zeros((h, w), "B")
    cv.ellipse(mask, center, axes, float(rng.uniform(0, 180)), 0, 360, 1, -1)
    source = np.roll(other, rng.integers([h, w]), axis=(0, 1))
    return np.where(mask[:, :, None] > 0, source, patch), mask


def pools(field):
    return np.stack([field, *[cv.blur(field, (n, n)) for n in (5, 11, 23)]], axis=-1)


@dataclass
class Support:
    ref: Reference
    usual: np.ndarray
    peak: np.ndarray

    @classmethod
    def learn(cls, ref, train):
        raw = [maps(p, ref, {})["distance"] for p in train]
        usual = scale(raw)
        peak = np.maximum.reduce([pools(field / usual) for field in raw])
        return cls(ref, usual, np.maximum(peak, 1e-4))

    def features(self, patch):
        raw = maps(patch, self.ref, {})["distance"]
        local = pools(raw / self.usual)
        return np.log1p(np.concatenate([pools(raw), local, local / self.peak], axis=-1))


def examples(ref, patches, seed=42):
    rng = np.random.default_rng(seed)
    rows = []
    for i, patch in enumerate(patches):
        query, mask = transfer(patch, patches[(i + 1) % len(patches)], rng)
        x = ref.features(query).reshape(-1, 12)
        y = mask.ravel()
        ids = np.concatenate([rng.choice(np.flatnonzero(y == v), 256) for v in (0, 1)])
        rows.append(np.column_stack((x[ids], y[ids])))
    return np.vstack(rows)


@torch.random.fork_rng(devices=[])
def fit(groups, seed):
    torch.manual_seed(seed)
    data = torch.from_numpy(np.concatenate(groups))
    net = nn.Sequential(
        nn.Linear(12, 32), nn.SiLU(), nn.Linear(32, 16), nn.SiLU(), nn.Linear(16, 1)
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.005)
    for _ in range(500):
        sample = data[torch.randint(len(data), (1024,))]
        loss = nn.functional.binary_cross_entropy_with_logits(
            net(sample[:, :12])[:, 0], sample[:, 12]
        )
        opt.zero_grad()
        loss.backward()
        opt.step()

    @torch.no_grad()
    def predict(values):
        return net(torch.from_numpy(values)).numpy()[..., 0]

    return predict

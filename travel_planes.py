"""Fit supporting lines to normal locations with a learned orientation."""

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from normal_parts.live_mobile import gray
from travel_extent import extreme_points, scale
from travel_support import ranks, samples
from vacant_area import interior


class Planes(nn.Module):
    def __init__(self, count, seed):
        super().__init__()
        if count < 3:
            raise ValueError("Too few supporting lines")
        rng = np.random.default_rng(seed)
        self.register_buffer("base", torch.arange(count) * float(2 * np.pi / count))
        self.angles = nn.Parameter(
            torch.tensor(rng.uniform(-0.25, 0.25, count), dtype=torch.float32)
        )

    def normals(self):
        angles = self.base + self.angles.tanh() * (torch.pi / len(self.base))
        return torch.stack([angles.cos(), angles.sin()], 0)

    def forward(self, vertices, points):
        w = self.normals()
        offsets = (vertices @ w).amax(0)
        return (points @ w - offsets).amax(-1)


def learn(pos, ref, seed, steps=250):
    model = Planes(12, seed)
    opt = torch.optim.Adam(model.parameters(), lr=0.04)
    vertices = torch.from_numpy(extreme_points(pos))
    other = torch.from_numpy(ref.reshape(-1, 2))
    rng = torch.Generator().manual_seed(seed)
    for _ in range(steps):
        ids = torch.randint(len(other), (1024,), generator=rng)
        cost = model(vertices, other[ids])
        loss = torch.sigmoid(-cost / 0.01).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return model.normals().detach().numpy()


def support(pos, w):
    # Boundaries extrapolated from the difference between the two most exposed views.
    projected = (pos @ w).max(1)
    second, first = np.partition(projected, -2, axis=0)[-2:]
    return first, first - second


@dataclass
class Hull:
    normals: np.ndarray
    offsets: np.ndarray
    gaps: np.ndarray
    radius: float

    @classmethod
    def learn(cls, rows, seed):
        pos, ref = samples(rows, 42)
        w = learn(pos, ref, seed)
        return cls(w, *support(pos, w), scale(rows))

    def maps(self, image):
        mask = interior(gray(image))
        xy = ranks(mask)
        distance = xy @ self.normals - self.offsets
        return {
            k: mask & (distance <= gap + 1e-6).all(-1)
            for k, gap in {
                "tight": 0,
                "spacing": self.gaps,
                "radius": self.radius,
                "half": self.radius / 2,
            }.items()
        }

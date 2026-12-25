"""Learn the appearance and support of boundaries shared by neighboring cells."""

from itertools import pairwise

import numpy as np
import torch
from torch import nn

from .layout import divider_plane, refine_axes


def segments(axes):
    for axis in (0, 1):
        for center in axes[axis][1:-1]:
            for lo, hi in pairwise(axes[1 - axis]):
                yield axis, center, lo, hi


def profiles(image, axes, radius, shift=0):
    gray = divider_plane(image, axes)
    result = []
    for axis, center, lo, hi in segments(axes):
        plane = gray.T if axis else gray
        pos = np.arange(-radius, radius + 1) + center + shift
        strip = plane[lo:hi, pos.clip(0, plane.shape[1] - 1)]
        result.append(np.median(strip, axis=0))
    return np.asarray(result, dtype="f") / 255


class BoundaryNet(nn.Module):
    """Distinguish a shared boundary from adjacent cell interiors."""

    def __init__(self, radius):
        super().__init__()
        self.radius = radius
        self.net = nn.Sequential(
            nn.Linear(2 * radius + 1, 24), nn.SiLU(), nn.Linear(24, 1)
        )

    def forward(self, x):
        return self.net(x - x.mean(-1, keepdim=True)).squeeze(-1)

    @classmethod
    def learn(cls, images, axes, seed):
        if all(len(x) <= 2 for x in axes):
            return None
        torch.manual_seed(seed)
        radius = max(2, round(min(np.diff(a).min() for a in axes) * 0.12))
        model = cls(radius)
        rows = []
        for im in images[:: max(1, len(images) // 64)]:
            grid = refine_axes(im, axes)
            rows.append([profiles(im, grid, radius, j * radius) for j in (0, -2, 2)])
        batch = torch.tensor(np.stack(rows))
        x = batch.transpose(0, 1).flatten(1, 2)
        # Recover each edge's typical visible width from its normal cross-section.
        typical = batch[:, 0].median(0).values.numpy()
        floor = typical.min(1, keepdims=True)
        model.support = typical > floor + 0.35 * (typical.max(1, keepdims=True) - floor)
        opt = torch.optim.AdamW(model.parameters(), lr=0.025)
        labels = torch.zeros(x.shape[:2])
        labels[0] = 1
        for _ in range(150):
            loss = nn.functional.binary_cross_entropy_with_logits(model(x), labels)
            opt.zero_grad()
            loss.backward()
            opt.step()
        return model.eval()

    @torch.no_grad()
    def scores(self, im, grid):
        # Perspective and camera motion can move an intact divider away
        # from its global grid line. Search the local neighborhood before
        # treating an entire shared edge as absent.
        step = max(1, self.radius // 4)
        offsets = [-2 * step, -step, 0, step, 2 * step]
        evidence = np.stack([profiles(im, grid, self.radius, d) for d in offsets])
        return self(torch.from_numpy(evidence)).amax(0).numpy()

    def calibrate(self, validation, axes):
        scores = np.stack([self.scores(im, refine_axes(im, axes)) for im in validation])
        self.limit = np.minimum(scores.min(0), 0)

    def predict(self, im, axes):
        grid = refine_axes(im, axes)
        missing = self.scores(im, grid) < self.limit
        score = np.zeros(im.shape[:2], "f")
        for dropped, support, (axis, center, lo, hi) in zip(
            missing, self.support, segments(grid)
        ):
            if dropped:
                plane = score.T if axis else score
                pos = center + np.flatnonzero(support) - self.radius
                plane[lo:hi, pos.clip(0, plane.shape[1] - 1)] = 0.95
        return score

"""Learn whether a rare patch sits on familiar material in a repeated layout."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch
from torch import nn

from .site_color_density import indices
from .site_stable_mass import bins


def examples(mass, fragment, train, seed):
    """Simulate stains on healthy parts, isolated additions and incidental specks."""
    rng = np.random.default_rng(seed)
    side = max(1, round(np.sqrt(fragment.template.sum()) * fragment.scale))
    yy, xx = np.mgrid[-side : side + 1, -side : side + 1]
    rows = []
    for image in train[::8]:
        active = mass.weights[bins(image)] >= mass.threshold
        for on_part in (True, False):
            candidates = np.argwhere(active == on_part)
            if not len(candidates):
                continue
            for y, x in candidates[rng.integers(len(candidates), size=10)]:
                area = cv.getRectSubPix(
                    active.astype("B"), xx.shape, (int(x), int(y))
                ).astype(bool)
                w, h = rng.uniform(0.06, 0.55, 2) * side
                patch = (xx / w) ** 2 + (yy / h) ** 2 <= 1
                warning = cv.dilate(patch.astype("B"), np.ones((9, 9), "B")).astype(
                    bool
                )
                remaining = area & ~patch
                rows.append(
                    [
                        (remaining & warning).sum() / warning.sum(),
                        patch.sum() / warning.sum(),
                        int(on_part),
                    ]
                )
                if on_part:
                    rows.append([rng.uniform(0.5, 1), rng.uniform(0, 0.05), 0])
    return np.float32(rows)


@dataclass
class SurfacePatch:
    net: nn.Module

    @classmethod
    def learn(cls, mass, fragment, train, seed):
        rows = examples(mass, fragment, train, seed)
        if not len(rows) or len(np.unique(rows[:, 2])) < 2:
            return None
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            net = nn.Sequential(nn.Linear(2, 16), nn.SiLU(), nn.Linear(16, 1))
            optimizer = torch.optim.AdamW(net.parameters(), lr=0.025)
            x = torch.from_numpy(rows)
            weight = (1 - x[:, 2]).sum() / x[:, 2].sum()
            for _ in range(400):
                loss = nn.functional.binary_cross_entropy_with_logits(
                    net(x[:, :2]).flatten(), x[:, 2], pos_weight=weight
                )
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            return cls(net.eval())

    @torch.no_grad()
    def predict(self, mass, unseen, image, prior):
        if not prior.any():
            return prior
        rare = prior & unseen.table[indices(image)]
        if rare.sum() <= 2 * unseen.limit:
            return prior
        _, labels, stats, _ = cv.connectedComponentsWithStats(rare.astype("B"))
        largest = 1 + stats[1:, 4].argmax()
        material = mass.weights[bins(image)] >= mass.threshold
        total = prior.sum()
        features = torch.tensor(
            [(material & prior & ~rare).sum() / total, stats[largest, 4] / total],
            dtype=torch.float32,
        )
        if self.net(features).item() <= 0:
            return prior
        refined = cv.blur((labels == largest).astype("f"), (3, 3)) > 0.3
        return refined if refined.any() else prior

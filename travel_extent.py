"""Learn an enclosing decision surface from the most exposed normal positions."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch
from torch import nn

from normal_parts.live_mobile import gray
from travel_support import ranks, samples, score
from vacant_area import interior


def extreme_points(pos):
    # A convex classifier attains its maximum on a vertex. Include every view.
    return np.concatenate([cv.convexHull(x)[:, 0] for x in pos])


class ConvexCost(nn.Module):
    def __init__(self, width=12):
        super().__init__()
        self.faces = nn.Linear(2, width)

    def forward(self, x):
        return -self.faces(x).amax(-1, keepdim=True)


@torch.random.fork_rng(devices=[])
def fit(pos, ref, seed, steps=600):
    torch.manual_seed(seed)
    model = ConvexCost()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.025)
    vertices = torch.from_numpy(extreme_points(pos))
    other = torch.from_numpy(ref.reshape(-1, 2))
    for _ in range(steps):
        x = other[torch.randint(len(other), (1024,))]
        # Penalize the worst excluded normal point and the area accepted as normal.
        covered = model((vertices - 0.5) * 4).min()
        volume = torch.sigmoid(model((x - 0.5) * 4)).mean()
        loss = volume + torch.relu(-covered)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return model.eval()


def scale(rows):
    sizes = []
    for im, parts in rows:
        fg = interior(im)
        _, _, stats, _ = cv.connectedComponentsWithStats(parts.astype("B"))
        sizes.extend(np.sqrt(stats[1:, cv.CC_STAT_AREA] / (np.pi * fg.sum())))
    return float(np.median(sizes))


@dataclass
class Extent:
    net: nn.Module
    threshold: float
    lo: np.ndarray
    hi: np.ndarray
    radius: float

    @classmethod
    def learn(cls, rows, seed):
        pos, ref = samples(rows, 42)
        net = fit(pos, ref, seed)
        threshold = float(score(net, extreme_points(pos)).min())
        return cls(net, threshold, pos.min((0, 1)), pos.max((0, 1)), scale(rows))

    def maps(self, image):
        mask = interior(gray(image))
        xy = ranks(mask)
        cost = score(self.net, xy)
        # Translate the learned normalized component radius into score units per face.
        with torch.no_grad():
            faces = self.net.faces
            normals = faces.weight.norm(dim=1)
            offset = 4 * self.radius * normals
            relaxed = (
                (faces((torch.from_numpy(xy) - 0.5) * 4) - offset).amax(-1).numpy()
            )
        gap = np.maximum(self.lo - xy, xy - self.hi).max(-1)
        return {
            "learned": mask & (cost >= self.threshold - 1e-5),
            "expanded": mask & (relaxed <= -self.threshold + 1e-5),
            "range": mask & (gap <= 0),
            "padded": mask & (gap <= self.radius),
        }

"""Learn whether the added area of a boundary proposal contains displaced material."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch
from torch import nn

from material_boundary_review import BoundaryReview
from normal_parts import material_transition as boundary
from normal_parts import texture_occupancy as occupancy


def pairs(view, region, cut, rng):
    """Match strips by distance to the discovered boundary and by column."""
    y, x = np.where(region)
    other = 2 * cut + 1 - y
    keep = (y <= cut) & (other < len(region))
    y, x, other = y[keep], x[keep], other[keep]
    both = region[other, x]
    if not both.any():
        return
    depth = rng.integers(1, 1 + (cut - y[both] + 1).max())
    take = both & (cut - y < depth)
    if not take.any():
        return
    field = boundary.features(view)
    top = field[y[take], x[take]].mean(0)
    bottom = field[other[take], x[take]].mean(0)
    for direction, normal, moved in ((-1, top, bottom), (1, bottom, top)):
        yield [direction, *normal], [direction, *moved]


def examples(views, region, cuts, seed):
    rng = np.random.default_rng(seed)
    return np.asarray(
        [
            pair
            for view, cut in zip(views, cuts, strict=True)
            for pair in pairs(view, region, cut, rng)
        ],
        dtype=np.float32,
    ).reshape(-1, 2, 4)


@torch.random.fork_rng(devices=[])
def train_gate(data, seed):
    torch.manual_seed(seed)
    x = torch.from_numpy(data.reshape(-1, 4))
    y = torch.tensor([0.0, 1.0]).repeat(len(data))
    center = x.mean(0)
    scale = x.std(0).clamp_min(1e-5)
    x = (x - center) / scale
    net = nn.Sequential(nn.Linear(4, 16), nn.SiLU(), nn.Linear(16, 1))
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.02)
    for _ in range(250):
        loss = nn.functional.binary_cross_entropy_with_logits(net(x).flatten(), y)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    @torch.no_grad()
    def classify(samples):
        values = torch.as_tensor(samples, dtype=torch.float32)
        return (net((values - center) / scale).squeeze(-1) > 0).numpy()

    return classify


@dataclass
class MaterialEvidence:
    turn: int
    center: float
    classify: object

    @classmethod
    def fit(cls, train, seed):
        samples = np.stack([occupancy.texture(im) for im in train])
        region = occupancy.discover(samples)
        if region is None:
            return None
        axis = boundary.discover_axis(samples, region)
        if axis is None:
            return None
        turn, inside, cuts = axis
        data = examples(np.rot90(samples, turn, axes=(1, 2)), inside, cuts, seed)
        if not len(data):
            return None
        return cls(turn, float(np.median(cuts)), train_gate(data, seed))

    def accepts(self, image, extra):
        view = np.rot90(occupancy.texture(image), self.turn)
        support = cv.resize(
            np.rot90(extra, self.turn).astype("f"),
            view.shape[::-1],
            interpolation=cv.INTER_AREA,
        )
        if not support.any():
            return False
        direction = np.sign(
            np.arange(len(view)) @ support.sum(1) / support.sum() - self.center
        )
        features = np.average(
            boundary.features(view).reshape(-1, 3), axis=0, weights=support.ravel()
        )
        return bool(self.classify([direction, *features]))


@dataclass
class LearnedReview(BoundaryReview):
    evidence: MaterialEvidence

    @classmethod
    def fit(cls, train, valid, seed):
        evidence = MaterialEvidence.fit(train, seed)
        if evidence is None:
            return None
        base = BoundaryReview.fit(train, valid, seed)
        if base is None:
            return None
        return cls(base.memory, base.limit, base.transition, evidence)

    def extend(self, image, patch):
        band = self.transition(image, np.zeros_like(patch))
        extra = band & ~patch
        if extra.any() and self.evidence.accepts(image, extra):
            return patch | band
        return patch

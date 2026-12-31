"""Estimate the spatial extent of inventory conflicts from healthy landmark motion."""

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from normal_parts import conserved_types as types
from normal_parts.live_grid import restore


def ordered(points, axis):
    order = np.argsort(points @ axis, axis=1)
    return np.take_along_axis(points, order[..., None], axis=1)


def labels(points, radius, shape):
    y, x = np.indices(shape)
    xy = np.stack([x, y], -1).astype("f")
    delta = xy[None, None] - points[:, :, None, None]
    d = (delta**2).sum(-1)
    owner = d.argmin(1)
    valid = d.min(1) <= radius**2
    return xy, owner, valid


@torch.random.fork_rng(devices=[])
def territory(points, radius, shape, seed, steps=400):
    torch.manual_seed(seed)
    mean = points.mean((0, 1))
    axis = np.linalg.svd((points - mean).reshape(-1, 2), full_matrices=False)[2][0]
    positions = ordered(points, axis).astype("f")
    xy, owner, valid = labels(positions, radius, shape)
    z = torch.as_tensor((xy - mean) / radius, dtype=torch.float32)
    y = torch.from_numpy(np.where(valid, owner + 1, 0)).long().flatten(1)
    net = nn.Sequential(
        nn.Linear(2, 32),
        nn.SiLU(),
        nn.Linear(32, 32),
        nn.SiLU(),
        nn.Linear(32, points.shape[1] + 1),
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.01)
    for _ in range(steps):
        b = torch.randint(len(y), (1024,))
        j = torch.randint(y.shape[1], (1024,))
        pred = net(z.flatten(0, 1)[j])
        loss = nn.functional.cross_entropy(pred, y[b, j])
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        prob = net(z).softmax(-1).numpy()
    empirical = np.stack(
        [((owner == i) & valid).mean(0) for i in range(points.shape[1])]
    )
    return axis, positions.mean(0), prob[..., 1:].transpose(2, 0, 1), empirical


@dataclass
class Territory:
    infer: object
    mask: np.ndarray
    radius: int
    count: int
    threshold: float
    axis: np.ndarray
    centers: np.ndarray
    prob: np.ndarray
    empirical: np.ndarray

    @classmethod
    def fit(cls, small, held, seed):
        data = types.model(small, held, seed)
        if data is None:
            return None
        infer, _ = data
        mask, r, n, points, threshold, _ = types.discover(small)
        return cls(
            infer,
            mask,
            r,
            n,
            threshold,
            *territory(points[:, :n, 1:], r, mask.shape, seed),
        )

    def candidates(self, image):
        small = types.thumbnail(image)
        quantity, _, confirmed, local = self.infer(small)
        if (
            quantity.any()
            or not confirmed.any()
            or not local.any()
            or np.array_equal(local, self.mask)
        ):
            return {}
        peaks = types.peaks(small, self.mask, self.radius)
        visible = peaks[peaks[:, 0] > self.threshold, 1:]
        if len(visible) != self.count:
            return {}
        observed = ordered(visible[None], self.axis)[0].astype(int)
        selected = local[observed[:, 1], observed[:, 0]].astype(bool)
        if not selected.any() or selected.all():
            return {}
        predicted = selected[self.prob.argmax(0)]
        empirical = selected[self.empirical.argmax(0)]
        y, x = np.indices(local.shape)
        xy = np.stack([x, y], -1)

        def nearest(centers):
            return selected[((xy[..., None, :] - centers) ** 2).sum(-1).argmin(-1)]

        choices = {
            "original": local,
            "fixed": self.mask & nearest(self.centers),
            "current": self.mask & nearest(observed),
            "network": self.mask & predicted,
            "sample": self.mask & empirical,
            "possible": predicted & (self.empirical.sum(0) > 0),
        }
        return {k: restore(v | local, image.shape[:2]) for k, v in choices.items()}

    def predict(self, image, prior):
        if not prior.any():
            return prior
        options = self.candidates(image)
        if not options or not np.array_equal(prior, options["original"]):
            return prior
        return options["network"]

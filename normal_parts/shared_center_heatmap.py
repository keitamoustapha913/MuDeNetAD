"""Learn distinct centers from consistent sets of aligned healthy parts."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch
from torch import nn

from . import shared_occupancy_strip as st
from . import shared_residue as dense
from . import shared_spoke_groups as previous
from . import shared_tip_window as tw


def references(groups):
    positions = [
        [
            r.origin
            for r in group
            if r.quality >= 0.7 and tw.signal(r.pixels)[32:48, 1].mean() > 0.25
        ]
        for group in groups
    ]
    if not positions:
        return [], []
    totals = list(map(len, positions))
    count = int(np.bincount(totals).argmax())
    if not count or totals.count(count) <= len(groups) / 2:
        return [], []
    ids = [i for i, n in enumerate(totals) if n == count]
    return ids, [positions[i] for i in ids]


def heatmap(pts, shape):
    points = (torch.tensor(np.stack(pts)) - 1.5) / 4
    y, u = torch.meshgrid(torch.arange(shape[0]), torch.arange(shape[1]), indexing="ij")
    d2 = (
        (u - points[:, :, 0, None, None]) ** 2 + (y - points[:, :, 1, None, None]) ** 2
    ).amin(1)
    return torch.exp(-d2 / 6)


@torch.random.fork_rng(devices=[])
def train(xs, groups, seed):
    torch.manual_seed(seed)
    ids, pts = references(groups)
    if len(ids) < 8 or min(xs[0].shape[-2:]) < 64:
        return None
    x = torch.tensor(np.stack(xs)[ids])
    target = heatmap(pts, x.shape[-2:])
    net = nn.Sequential(
        nn.Conv2d(3, 12, 3, padding=1),
        nn.SiLU(),
        nn.Conv2d(12, 12, 3, dilation=2, padding=2),
        nn.SiLU(),
        nn.Conv2d(12, 12, 3, dilation=4, padding=4),
        nn.SiLU(),
        nn.Conv2d(12, 1, 3, padding=1),
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.006)
    for j in range(350):
        i = torch.randint(len(ids), (6,))
        xx = x[i]
        yy = target[i]
        flip = [a for a in [-1, -2] if torch.rand(()) > 0.5]
        xx = xx.flip(flip).rot90(j % 4, (-1, -2))
        yy = yy.flip(flip).rot90(j % 4, (-1, -2))
        # sample crops including background
        h, w = yy.shape[1:]
        v, u = torch.randint(h - 63, (1,)).item(), torch.randint(w - 63, (1,)).item()
        z = net(xx[:, :, v : v + 64, u : u + 64])[:, 0]
        loss = nn.functional.binary_cross_entropy_with_logits(
            z, yy[:, v : v + 64, u : u + 64], pos_weight=torch.tensor(50.0)
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval()


@torch.no_grad()
def field(x, net):
    a = torch.tensor(x)[None]
    return (
        torch.stack([net(a.rot90(i, (-1, -2))).rot90(-i, (-1, -2)) for i in range(4)])
        .mean(0)[0, 0]
        .sigmoid()
        .numpy()
    )


def combine(prior, mask):
    if not prior.any():
        return mask
    if not (prior & mask).any():
        return prior
    return prior | mask


def propose(image, model, net):
    if net is None:
        # Control using the old segmentation with smaller smoothing and peak windows.
        prob = st.probabilities(image, model)
        return st.match_centers(image, cv.blur(prob[1], (3, 3)), model, 0.5, 7)
    return st.match_centers(image, field(dense.channels(image), net), model, 0.5, 7)


def cutoff(net, groups):
    return max(
        [float(np.log(99))] + [v for g in groups for v, _ in tw.score(g, net, False)]
    )


@dataclass
class Centers:
    model: st.Shortfall
    net: nn.Module | None
    tip: nn.Module
    limit: float
    old: nn.Module
    old_limit: float

    @classmethod
    def learn(cls, model, images, valid, seed, *, narrow=False):
        if (
            model is None
            or not len(valid)
            or not 98 <= model.ends[0] <= 104
            or model.ends[1] > 162
        ):
            return None
        original = [st.strips(im, model, threshold=0.05) for im in images]
        net = (
            None
            if narrow
            else train([dense.channels(im) for im in images], original, seed)
        )
        if not narrow and net is None:
            return None
        groups = [propose(im, model, net) for im in [*images, *valid]]
        tip = tw.train(groups[: len(images)], model.ends[0], seed)
        old = tw.train(original, model.ends[0], seed)
        if tip is None or old is None:
            return None
        return cls(model, net, tip, cutoff(tip, groups), old, cutoff(old, groups))

    def decide(self, rows, prior):
        def draw(net, limit):
            return tw.outline(
                tw.score(rows, net, False),
                limit,
                self.model.ends,
                prior.shape,
                adjust=True,
            )

        mask = draw(self.tip, self.limit)
        return {
            "prior": prior,
            "frozen": combine(prior, draw(self.old, self.old_limit)),
            "empty": prior if prior.any() else mask,
            "replace": mask if mask.any() else prior,
            "joint": combine(prior, mask),
        }

    def options(self, image, prior):
        return self.decide(propose(image, self.model, self.net), prior)


@dataclass
class Inspector:
    base: previous.Inspector
    centers: Centers | None

    @classmethod
    def learn(cls, sources, images, valid, seed):
        base = previous.Inspector.learn(sources, images, valid, seed)
        return cls(base, Centers.learn(st.find_model(base), images, valid, seed))

    def predict(self, image):
        prior = self.base.predict(image)
        return (
            prior
            if self.centers is None
            else self.centers.options(image, prior)["joint"]
        )

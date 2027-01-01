"""Estimate two-sided material changes from learned region summaries."""

from itertools import combinations

import numpy as np
import torch
from torch import nn


def describe(image, model):
    values = model.encode(image)
    return np.stack([values[r.mask].mean(0) for r in model.groups["core"]])


def projection(values, center, pairs):
    a, b = np.asarray(pairs).T
    axis = center[b] - center[a]
    direction = axis / np.maximum((axis * axis).sum(1, keepdims=True), 1.0e-6)
    delta = values - center
    return np.stack(
        [
            (delta[..., a, :] * direction).sum(-1),
            -(delta[..., b, :] * direction).sum(-1),
        ],
        -1,
    )


@torch.random.fork_rng(devices=[])
def fit(data, seed):
    torch.manual_seed(seed)
    bank = torch.from_numpy(data.reshape(-1, 2))
    net = nn.Sequential(
        nn.Linear(2, 32), nn.SiLU(), nn.Linear(32, 16), nn.SiLU(), nn.Linear(16, 1)
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.008)
    for _ in range(500):
        native = bank[torch.randint(len(bank), (256,))]
        fraction = torch.rand_like(native) * 0.75 + 0.125
        fraction[:64, 0] = 0
        fraction[64:128, 1] = 0
        fraction[128:160] = 0
        fraction[160:, 1] = (1 - fraction[160:, 0] + torch.randn(96) * 0.08).clamp(0, 1)
        x = native * (1 - fraction) + (1 - native.flip(1)) * fraction
        loss = nn.functional.binary_cross_entropy_with_logits(
            net(x).flatten(), (torch.arange(256) >= 160).float()
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval()


class Transfer:
    def __init__(self, model, train, valid=None, seed=None):
        self.model = model
        self.pairs = list(combinations(range(len(model.groups["core"])), 2))
        data = np.stack([describe(im, model) for im in train[::3]])
        self.center = data.mean(0)
        self.net = None
        if valid is None:
            return
        self.net = fit(projection(data, self.center, self.pairs), seed)
        self.limit = np.stack([self.measure(im) for im in valid]).max(0)

    @torch.no_grad()
    def measure(self, image):
        d = projection(describe(image, self.model), self.center, self.pairs)
        if self.net is None:
            return d
        score = self.net(torch.from_numpy(d)).numpy()
        return np.concatenate([d, score], 1)


def active_region(image, mask, level):
    import cv2 as cv

    from .materials import saturation

    area = cv.blur((saturation(image) > level).astype("f"), (23, 23))
    result = mask & (area > 0.23)
    return result


def masks(model, shape):
    import cv2 as cv

    return [
        cv.resize(m.mask.astype("B"), shape[::-1], interpolation=cv.INTER_NEAREST) > 0
        for m in model.groups["learned"]
    ]


def choose(stats, prior_area, transfers, pair_index, sizes, visible):
    if stats.get("ratio", 0) > 1 and np.median(stats["rough"]) < 0.1:
        return "rough", None
    if pair_index is not None:
        x, y = transfers[pair_index][:2]
        if min(x, y) > 0 and max(x, y) < 2 / 3:
            return "pair", None
    for j, (area, support) in enumerate(zip(sizes, visible, strict=True)):
        if stats.get("single") == j and support < 0.6 * area:
            return "missing", j
        if support < 0.3 * area and 0 < prior_area < area - support:
            return "missing", j
    if pair_index is not None:
        return "origin", None
    return "prior", None


class TransferReview:
    def __init__(self, prior, repair=None, transfer=None, level=None):
        self.prior = prior
        self.repair = repair
        self.transfer = transfer
        self.level = level

    @classmethod
    def learn(cls, train, valid, seed):
        from moving_damage import DamageReview

        from .materials import coverage_level
        from .shared_repair import Repair

        prior = DamageReview.learn(train, valid, seed)
        inspector = prior.base.inspector
        if inspector.route != "mixture":
            return cls(prior)
        repair = Repair(inspector.model, train)
        model = repair.review.origin.base.base
        return cls(prior, repair, Transfer(model, train), coverage_level(train)[0])

    def predict(self, image):
        if self.repair is None:
            return self.prior.predict(image)
        prior = self.repair.model.predict(image)
        if not prior.any():
            return self.prior.predict(image)
        opts, stats = self.repair.options(image, prior)
        regions = self.repair.review.masks
        shown = [active_region(image, m, self.level) for m in regions]
        index = None
        if "pair" in opts:
            index = next(
                j
                for j, (a, b) in enumerate(self.transfer.pairs)
                if np.array_equal(regions[a] | regions[b], opts["pair"])
            )
        name, j = choose(
            stats,
            prior.sum(),
            self.transfer.measure(image),
            index,
            [m.sum() for m in regions],
            [m.sum() for m in shown],
        )
        if name == "missing":
            return regions[j] & ~shown[j]
        if name == "origin" and not np.array_equal(prior, opts["pair"]):
            return prior
        return opts.get(name, prior)

"""Measure the persistence of learned local appearances inside normal regions."""

import cv2 as cv
import numpy as np
import torch
from torch import nn

from .mixture import coherence, colors

FACTORS = (1, 0.75, 0.5, 0.25)
METHODS = (
    "amount",
    "coherent",
    "conditional",
    "dense",
    "peak",
    "interior",
    "stable",
    "region",
)


def statistics(mask, p, inside):
    amount = p.mean(0)
    pairs = coherence(mask, p)
    field = np.zeros((*mask.shape, p.shape[1]), "f")
    field[mask] = p
    local = cv.blur(field, (7, 7))[mask]
    dense = (local**4).mean(0)
    peak = local.max(0)
    inner = local[inside].mean(0)
    return np.stack(
        [amount, pairs, pairs / amount.clip(1e-8), dense, peak, inner, pairs, pairs]
    )


class Ingredients:
    def __init__(self, train, val, mask, seed):
        from .repeatable import interior

        self.mask = mask
        self.inside = interior(mask)[mask]
        x = torch.from_numpy(np.concatenate([colors(im)[mask][::5] for im in train]))
        self.mean = x.mean(0)
        self.std = x.std(0).clamp_min(0.0001)
        x = (x - self.mean) / self.std
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            net = nn.Sequential(nn.Linear(6, 32), nn.SiLU(), nn.Linear(32, 8))
            centers = nn.Parameter(x[torch.randperm(len(x))[:8]].clone())
            opt = torch.optim.AdamW([*net.parameters(), centers], lr=0.01)
            for _ in range(600):
                batch = x[torch.randint(len(x), (1024,))]
                p = net(batch).softmax(-1)
                # Reconstruct each patch with a soft selection of representative colors.
                loss = (
                    (p * ((batch[:, None] - centers[None]) ** 2).mean(-1))
                    .sum(-1)
                    .mean()
                )
                loss += 0.1 * (p.mean(0) * 8 - 1).square().mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
            self.net = net.eval()
        rows = np.stack([self.measure(colors(im)) for im in (*train, *val)])
        self.low = rows.min(0)
        self.high = rows.max(0)
        self.mid = np.median(rows, 0)
        # Require evidence for recurring solid patches in normal images.
        self.low[-2, self.mid[4] < 0.75] = 0
        if np.median(self.mid[4]) <= 0.5:
            self.low[-1] = 0

    @torch.no_grad()
    def measure(self, x):
        p = (
            self.net((torch.from_numpy(x[self.mask]) - self.mean) / self.std)
            .softmax(-1)
            .numpy()
        )
        return statistics(self.mask, p, self.inside)

    def signals(self, x):
        values = self.measure(x)
        scores = np.divide(
            values, self.low, out=np.ones_like(values), where=self.low > 1e-8
        )
        return scores.min(1), (values > self.high).any(1)


class IngredientCheck:
    def __init__(self, base, train, val, seed):
        self.regions = [
            Ingredients(train, val, m.mask, seed) for m in base.groups["learned"]
        ]

    def options(self, im):
        x = colors(im)
        signals = [r.signals(x) for r in self.regions]
        masks = {}
        for i, name in enumerate(METHODS):
            for factor in FACTORS:
                for both in (True, False):
                    selected = [
                        r.mask
                        for r, (scores, high) in zip(self.regions, signals, strict=True)
                        if scores[i] < factor and (not both or high[i])
                    ]
                    if selected:
                        key = f"{name}_{factor}_{both}"
                        masks[key] = (
                            cv.resize(
                                np.uint8(np.logical_or.reduce(selected)),
                                im.shape[1::-1],
                                interpolation=cv.INTER_NEAREST,
                            )
                            > 0
                        )
        return masks


class IngredientInspector:
    """Check a silent image for lost patterns in spatially coherent mixtures."""

    def __init__(self, prior, model):
        self.prior = prior
        self.model = model

    @classmethod
    def learn(cls, prior, train, val, seed):
        model = (
            None
            if prior.model is None
            else IngredientCheck(prior.model, train, val, seed)
        )
        return cls(prior, model)

    def predict(self, im):
        previous = self.prior.predict(im)
        if self.model is None or previous.any():
            return previous
        return self.model.options(im).get("region_0.5_False", previous)

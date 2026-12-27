"""Estimate local material exchanges from automatically learned region identities."""

import cv2 as cv
import numpy as np
import torch
from torch import nn

from .repeatable import interior


def classifier(x, masks, seed):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        banks = [torch.tensor(x[:, m].reshape(-1, x.shape[-1])) for m in masks]
        model = nn.Sequential(
            nn.Linear(x.shape[-1], 48),
            nn.SiLU(),
            nn.Linear(48, 32),
            nn.SiLU(),
            nn.Linear(32, len(masks)),
        )
        opt = torch.optim.AdamW(model.parameters(), lr=0.004)
        for _ in range(800):
            batch = torch.cat([b[torch.randint(len(b), (128,))] for b in banks])
            loss = nn.functional.cross_entropy(
                model(batch), torch.arange(len(banks)).repeat_interleave(128)
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
    return model.eval()


class Intruder:
    def __init__(self, base, train, val, seed):
        self.base = base
        self.masks = [r.mask for r in base.groups["learned"]]
        self.whole = [r.mask for r in base.groups["whole"]]
        self.parents = [
            int(np.argmax([(w & m).sum() for w in self.whole])) for m in self.masks
        ]
        outside = ~np.logical_or.reduce(self.whole)
        x = np.stack([base.encode(im) for im in train[::3]])
        self.net = classifier(x, [interior(m) for m in self.masks] + [outside], seed)
        normal = np.stack([self.mass(self.prob(im)) for im in val])
        self.peak = normal.max(0)
        self.typical = np.median(normal, axis=0)

    @torch.no_grad()
    def prob(self, im):
        return self.net(torch.tensor(self.base.encode(im))).softmax(-1).numpy()

    def mass(self, p):
        return np.stack([p[m].mean(0) for m in self.masks])

    def options(self, im):
        p = self.prob(im)
        mass = self.mass(p)
        out = {}
        for factor in [1, 1.25, 1.5, 2]:
            for i, m in enumerate(self.masks):
                for j in range(len(self.masks)):
                    if j == i:
                        continue
                    excess = mass[i, j] - self.typical[i, j]
                    if excess <= max(
                        0.02, (self.peak[i, j] - self.typical[i, j]) * factor
                    ):
                        continue
                    for key, v in [
                        ("soft", p[:, :, j] > 0.5),
                        ("max", p.argmax(2) == j),
                        (
                            "wide",
                            cv.dilate(
                                np.uint8(p[:, :, j] > 0.5), np.ones((5, 5), "uint8")
                            )
                            > 0,
                        ),
                    ]:
                        pixels = m & v
                        if pixels.any():
                            name = f"{key}_{factor}"
                            out.setdefault(name, np.zeros_like(m))
                            out[name] |= pixels
                            if (
                                self.parents.count(self.parents[i]) == 1
                                and self.parents[i] != self.parents[j]
                                and mass[i, i] > self.typical[i, i] * 0.5
                            ):
                                out.setdefault("local_" + name, np.zeros_like(m))
                                out["local_" + name] |= pixels
        return {
            k: cv.resize(
                v.astype("uint8"), im.shape[1::-1], interpolation=cv.INTER_NEAREST
            )
            > 0
            for k, v in out.items()
        }


def same_compartment(base, models, im):
    """Only refine an existing warning if it covered one entire inventory region."""
    prior = base.options(im)[1].get("core_1")
    return prior is not None and any(np.array_equal(prior, m.region) for m in models)


def proposals(model, models, im):
    out = model.options(im)
    for part in models:
        for key, mask in part.options(im).items():
            out.setdefault(key, np.zeros_like(mask))
            out[key] |= mask
    return out


class IntruderInspector:
    def __init__(self, prior, model, models):
        self.prior = prior
        self.model = model
        self.models = models

    @classmethod
    def learn(cls, prior, base, train, val, seed):
        from .portion import discover

        if base is None:
            return cls(prior, None, [])
        return cls(
            prior, Intruder(base, train, val, seed), discover(base, train, val, seed)
        )

    def predict(self, im):
        previous = self.prior.predict(im)
        if self.model is None or (
            previous.any() and not same_compartment(self.model.base, self.models, im)
        ):
            return previous
        opts = proposals(self.model, self.models, im)
        for key in ("local_max_2", "type", "empty"):
            if key in opts:
                return opts[key]
        return previous

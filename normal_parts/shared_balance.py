"""Discover latent item roles by favoring variation within sets and stable totals."""

import cv2 as cv
import numpy as np
import torch
from torch import nn

from . import item_indent as dent


def itcode(bank):
    a = bank[:, 16:-16, 16:-16].astype("f")
    g = a.mean(-1)
    tex = np.stack([cv.absdiff(t, cv.GaussianBlur(t, (5, 5), 1)) for t in g])
    return np.c_[a.mean((1, 2)), a.std((1, 2)), tex.mean((1, 2)), tex.std((1, 2))]


@torch.random.fork_rng(devices=[])
def balance(features, count, seed):
    torch.manual_seed(seed)
    x = torch.tensor(features, dtype=torch.float32)
    mean = x.mean(0)
    std = x.std(0).clamp_min(0.001)
    x = ((x - mean) / std).reshape(-1, count, len(mean))
    net = nn.Sequential(
        nn.Linear(len(mean), 32), nn.SiLU(), nn.Linear(32, 1), nn.Sigmoid()
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.015)
    for _ in range(500):
        y = net(x + torch.randn_like(x) * 0.05).squeeze(-1)
        loss = y.sum(1).var() - 0.5 * y.var()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net, mean, std


@torch.no_grad()
def votes(model, features, count):
    net, mean, std = model
    return (
        net((torch.tensor(features, dtype=torch.float32) - mean) / std)
        .reshape(-1, count)
        .numpy()
    )


def excessmask(im, frame, selected, cell):
    mask = (
        cv.resize(cell.astype("B"), im.shape[1::-1], interpolation=cv.INTER_NEAREST) > 0
    )
    y, x = np.where(mask)
    centers = frame @ np.array([32, 32, 1])
    closest = np.argmin(((np.stack([x, y], 1)[:, None] - centers) ** 2).sum(2), 1)
    mask[y, x] = selected[closest]
    return mask


class Balance:
    @classmethod
    def learn(cls, train, valid, seed, *, control=False):
        if not len(train) or not len(valid):
            return None
        self = cls()
        self.models = []
        for cell, params, bank, val in dent.banks(train, valid):
            count = params[0]
            if count < 2:
                continue
            features = itcode(bank)
            held = itcode(val)
            model = balance(features, count, seed)
            probs = votes(model, np.vstack([features, held]), count)
            counts = (probs > 0.5).sum(1)
            if counts.min() != counts.max() or counts[0] in (0, count):
                continue
            if control:
                permuted = np.random.default_rng(seed).permutation(features)
                alternative = balance(permuted, count, seed)
                for label, f in [("shuffled", permuted), ("held", held)]:
                    totals = (votes(alternative, f, count) > 0.5).sum(1)
                    print(seed, label, np.bincount(totals), flush=True)
            self.models.append(
                (cell, params, model, int(counts[0]), float(abs(probs - 0.5).min()))
            )
        return self if self.models else None

    def options(self, image):
        masks = {}
        for cell, params, model, expected, floor in self.models:
            bank, frames = dent.items.crops(image[None], cell, params)
            if not np.isfinite(frames).all():
                continue
            probs = votes(model, itcode(bank), params[0])[0]
            roles = probs > 0.5
            if roles.sum() == expected:
                continue
            selected = roles == (roles.sum() > expected)
            mask = excessmask(image, frames[0], selected, cell)
            masks["all"] = mask | masks.get("all", False)
            if abs(probs - 0.5).min() >= floor:
                masks["certain"] = mask | masks.get("certain", False)
                whole = (
                    cv.resize(
                        cell.astype("B"),
                        image.shape[1::-1],
                        interpolation=cv.INTER_NEAREST,
                    )
                    > 0
                )
                masks["whole"] = whole | masks.get("whole", False)
        yield from masks.items()


def choose(area, options, method="certain"):
    return method if not area and method in options else None


class BalanceReview:
    def __init__(self, prior, model):
        self.prior, self.model = prior, model

    @classmethod
    def learn(cls, train, valid, seed):
        from .shared_injury import InjuryReview

        return cls(
            InjuryReview.learn(train, valid, seed), Balance.learn(train, valid, seed)
        )

    def predict(self, image):
        prior = self.prior.predict(image)
        if prior.any() or self.model is None:
            return prior
        return dict(self.model.options(image)).get("certain", prior)

"""Recognize recurring unordered sets of healthy landmark appearances."""

import cv2 as cv
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from torch import nn

from .site_crowd import Crowd, interiorvec


class SetNet(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.encode = nn.Sequential(
            nn.Linear(width, 32), nn.SiLU(), nn.Linear(32, 12), nn.Tanh()
        )
        self.head = nn.Sequential(nn.Linear(12, 24), nn.SiLU(), nn.Linear(24, 1))

    def forward(self, x):
        return self.head(self.encode(x).sum(1))[:, 0]


@torch.random.fork_rng(devices=[])
def fit(x, seed):
    torch.manual_seed(seed)
    bank = torch.tensor(x, dtype=torch.float32)
    net = SetNet(bank.shape[-1])
    opt = torch.optim.AdamW(net.parameters(), lr=0.004)
    for _ in range(600):
        good = bank[torch.randint(len(bank), (64,))]
        shuffled = good.flatten(0, 1)[
            torch.randperm(good.size(0) * good.size(1))
        ].reshape_as(good)
        both = torch.cat([good, shuffled])
        loss = nn.functional.binary_cross_entropy_with_logits(
            net(both + 0.06 * torch.randn_like(both)),
            (torch.arange(len(both)) < len(good)).float(),
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval()


class Assortment:
    @classmethod
    def learn(cls, train, valid, seed, crowd=None):
        self = cls()
        c = crowd or Crowd.learn(train, valid, seed)
        if c is None:
            return None
        self.c = c
        self.center = c.reference.mean(0)
        self.bank = (c.reference - self.center).reshape(
            len(train), -1, len(self.center)
        )
        self.net = fit(self.bank, seed)
        self.mask = (
            cv.resize(
                cv.resize(
                    c.part.astype("B"),
                    (c.part.shape[1] // 4, c.part.shape[0] // 4),
                    interpolation=cv.INTER_NEAREST,
                ),
                c.part.shape[::-1],
                interpolation=cv.INTER_NEAREST,
            )
            > 0
        )
        scores = [s for im in valid if (s := self.scores(im)) is not None]
        if len(scores) < 0.9 * len(valid):
            return None
        self.limit = np.max(scores, 0).clip(1e-6)
        return self

    @torch.no_grad()
    def scores(self, im):
        c = self.c
        pts = np.column_stack(c.detector.locate(im))
        if not pts[-2, 2] > c.limit >= pts[-1, 2]:
            return None
        xy = pts[:-1, :2].astype(int)
        if not c.part[xy[:, 1], xy[:, 0]].all():
            return None
        x = interiorvec(im, pts[:-1], c.radius) / c.scale - self.center
        dist = cdist(self.bank.reshape(-1, len(self.center)), x).reshape(
            len(self.bank), len(x), len(x)
        )
        independent = dist.min((0, 1)).max()
        joint = min(a[linear_sum_assignment(a)].mean() for a in dist)
        logit = self.net(torch.tensor(x[None], dtype=torch.float32))
        return np.array([float((-logit).sigmoid().item()), joint, independent])

    def options(self, im):
        scores = self.scores(im)
        if scores is not None:
            for k, v in zip(
                ("net", "joint", "independent"), scores / self.limit, strict=True
            ):
                yield k, (float(v), self.mask)


def clear(area, options, method="net"):
    if not area or method not in options:
        return False
    score, size = options[method]
    return area == size and score <= 1


class AssortmentReview:
    def __init__(self, prior, model):
        self.prior = prior
        self.model = model

    @classmethod
    def learn(cls, train, valid, seed):
        from .shared_remainder import RemainderReview

        prior = RemainderReview.learn(train, valid, seed)
        if prior.model is None:
            return cls(prior, None)
        return cls(prior, Assortment.learn(train, valid, seed, prior.model.c))

    def predict(self, image):
        prior = self.prior.predict(image)
        if self.model is None or not np.array_equal(prior, self.model.mask):
            return prior
        options = {k: (s, m.sum()) for k, (s, m) in self.model.options(image)}
        return np.zeros_like(prior) if clear(prior.sum(), options) else prior

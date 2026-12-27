"""Find material boundaries by learning what stays predictable across normal views."""

import cv2 as cv
import numpy as np
import torch
from torch import nn

from .materials import compartments


def features(im):
    x = cv.resize(im, (im.shape[1] // 4, im.shape[0] // 4), interpolation=cv.INTER_AREA)
    gray = cv.cvtColor(im, cv.COLOR_BGR2GRAY)
    detail = [
        cv.resize(
            cv.absdiff(gray, cv.blur(gray, (s, s))),
            x.shape[1::-1],
            interpolation=cv.INTER_AREA,
        )
        for s in (3, 9, 23)
    ]
    z = np.dstack([x, cv.cvtColor(x, cv.COLOR_BGR2HSV)[:, :, 1], *detail]).astype("f")
    return np.concatenate([cv.blur(z, (s, s)) for s in (3, 11)], axis=2)


def learn_axis(x, mask, seed):
    dist = cv.distanceTransform(np.uint8(mask), cv.DIST_L2, 5)
    inside = dist > dist.max() * 0.3
    bank = torch.from_numpy(x[:, inside])
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        net = nn.Sequential(
            nn.Linear(bank.size(-1), 32), nn.SiLU(), nn.Linear(32, 1), nn.Tanh()
        )
        opt = torch.optim.AdamW(net.parameters(), lr=0.005)
        for _ in range(500):
            loc = torch.randint(bank.size(1), (512,))
            sample = bank[torch.randint(len(bank), (2, len(loc))), loc]
            a, b = net(sample).unbind(0)
            # Reward agreement at corresponding sites while discouraging a constant output.
            loss = -(a * b).mean() + 2 * ((a + b).mean() / 2).square()
            opt.zero_grad()
            loss.backward()
            opt.step()
    return net.eval()


@torch.no_grad()
def partition(net, x, val, mask):
    train_scores = net(torch.from_numpy(x[:, mask])).squeeze(-1).mean(0)
    held = net(torch.from_numpy(val[:, mask])).squeeze(-1)
    quality = float((held * train_scores).mean() - held.mean() * train_scores.mean())
    if quality < 0.5:
        return quality, [mask]
    field = np.zeros(mask.shape, "f")
    field[mask] = train_scores.numpy()
    high = cv.GaussianBlur(field, (0, 0), 2) > 0
    pieces = [mask & high, mask & ~high]
    if min(m.sum() for m in pieces) < 0.15 * mask.sum():
        return quality, [mask]
    return quality, pieces


def summarize(x, mask):
    a = x[:, mask]
    return np.concatenate([a.mean(1), a.std(1)], axis=1)


class Distribution:
    def __init__(self, x, val, mask):
        self.mask = mask
        train = summarize(x, mask)
        self.center = train.mean(0)
        cov = np.cov(train.T)
        self.metric = np.linalg.inv(
            cov
            + 0.01 * np.eye(len(cov)) * np.trace(cov) / len(cov)
            + np.eye(len(cov)) * 1e-8
        )
        self.limit = max(1e-6, self.distance(summarize(val, mask)).max())

    def distance(self, z):
        delta = z - self.center
        return np.sqrt(np.maximum(0, ((delta @ self.metric) * delta).sum(1)))

    def score(self, x):
        return float(self.distance(summarize(x[None], self.mask))[0] / self.limit)


def interior(mask):
    dist = cv.distanceTransform(mask.astype("uint8"), cv.DIST_L2, 5)
    core = dist > dist.max() * 0.3
    return core if core.any() else mask


class Repeatable:
    @classmethod
    def learn(cls, train, val, seed):
        _, parts = compartments(train)
        if len(parts) < 2:
            return None
        self = cls()
        data = np.stack([features(im) for im in train])
        self.mean = data.mean((0, 1, 2))
        self.std = data.std((0, 1, 2)).clip(1)
        data = (data - self.mean) / self.std
        held = np.stack([self.encode(im) for im in val])
        self.quality = []
        self.groups = {}
        masks = [
            cv.resize(
                m.astype("uint8"), data.shape[1:3][::-1], interpolation=cv.INTER_NEAREST
            )
            > 0
            for m in parts
        ]
        pieces = []
        for m in masks:
            net = learn_axis(data, m, seed)
            score, regions = partition(net, data, held, m)
            pieces.extend(regions)
            self.quality.append(score)
        for name, regions in [("whole", masks), ("learned", pieces)]:
            self.groups[name] = [Distribution(data, held, m) for m in regions]
        self.groups["core"] = [Distribution(data, held, interior(m)) for m in pieces]
        return self

    def encode(self, im):
        return (features(im) - self.mean) / self.std

    def options(self, im):
        x = self.encode(im)
        masks = {}
        scores = {}
        for name, regions in self.groups.items():
            values = [r.score(x) for r in regions]
            scores[name] = values
        scores["either"] = np.maximum(scores["core"], scores["learned"]).tolist()
        scores["common"] = np.minimum(scores["core"], scores["learned"]).tolist()
        for name, values in scores.items():
            regions = self.groups["whole" if name == "whole" else "learned"]
            for factor in (1, 1.25, 1.5, 2):
                out = np.zeros(x.shape[:2], bool)
                for r, v in zip(regions, values, strict=True):
                    if v > factor:
                        out |= r.mask
                if out.any():
                    masks[f"{name}_{factor}"] = (
                        cv.resize(
                            out.astype("uint8"),
                            im.shape[1::-1],
                            interpolation=cv.INTER_NEAREST,
                        )
                        > 0
                    )
        for key in ("core", "either", "learned"):
            values = scores[key]
            flags = [v > max(1, max(values) / 3) for v in values]
            if any(flags):
                out = np.logical_or.reduce(
                    [
                        m.mask
                        for m, flag in zip(self.groups["learned"], flags, strict=True)
                        if flag
                    ]
                )
                masks[key + "_dominant"] = (
                    cv.resize(
                        np.uint8(out), im.shape[1::-1], interpolation=cv.INTER_NEAREST
                    )
                    > 0
                )
        return scores, masks


class RepeatableInspector:
    def __init__(self, prior, model):
        self.prior = prior
        self.model = model

    @classmethod
    def learn(cls, prior, train, val, seed):
        return cls(prior, Repeatable.learn(train, val, seed))

    def predict(self, im):
        if self.model is not None:
            _, options = self.model.options(im)
            if "core_1" in options:
                return options["core_1"]
        return self.prior.predict(im)

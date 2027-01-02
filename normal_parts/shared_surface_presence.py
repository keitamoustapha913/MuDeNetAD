"""Discover recurring appearances inside regions of loose material."""

from collections.abc import Callable
from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch
from torch import nn

from .shared_blends import Blends, loose_material, select, variability
from .shared_grain import learnsite
from .shared_surface_origin import Inspector as Previous
from .shared_surface_origin import resize


def describe(im):
    x = cv.resize(im, (160, 128), interpolation=cv.INTER_AREA).astype("f") / 255
    h = cv.cvtColor(x, cv.COLOR_BGR2HSV)[:, :, 0] * np.float32(np.pi / 180)
    lab = cv.cvtColor(x, cv.COLOR_BGR2Lab)
    return np.dstack([np.cos(h), np.sin(h), lab, cv.blur(lab, (5, 5))])


@torch.random.fork_rng(devices=[])
def fit(x, seed, k):
    torch.manual_seed(seed)
    mean = x.mean((0, 1))
    std = x.std((0, 1)).clamp_min(0.01)
    x = (x - mean) / std
    net = nn.Sequential(nn.Linear(x.size(-1), 32), nn.SiLU(), nn.Linear(32, k))
    opt = torch.optim.AdamW(net.parameters(), lr=0.01)
    for _ in range(500):
        p = net(
            x[torch.randint(len(x), (16, 1)), torch.randint(x.size(1), (16, 128))]
        ).softmax(-1)
        loss = (
            torch.special.entr(p.clamp_min(1e-8)).sum(-1).mean()
            - torch.special.entr(p.mean(1).clamp_min(1e-8)).sum(-1).mean()
        )
        opt.zero_grad()
        loss.backward()
        opt.step()

    @torch.no_grad()
    def shares(x):
        return net((x - mean) / std).softmax(-1).mean(-2)

    return shares


def dilate(mask):
    return cv.dilate(mask.astype("B"), np.ones((13, 13), "B")) > 0


def saturation(im):
    x = cv.resize(im, (160, 128), interpolation=cv.INTER_AREA)
    s = cv.cvtColor(x, cv.COLOR_BGR2HSV)[:, :, 1]
    return s > cv.threshold(s, 0, 255, cv.THRESH_OTSU)[0]


def hue(x, width):
    return cv.blur(x[:, :, :2], (width, width))


def confident_labels(region, zone):
    """Leave uncertain transition pixels out of the training labels."""
    known = region | ~zone
    return known.flatten(), region[known]


def shortage(shares, floor):
    return bool(((shares + 0.001) < 0.5 * (floor + 0.001)).any())


@dataclass
class Coverage:
    support: np.ndarray
    low: float

    @classmethod
    def learn(cls, fields, zone):
        support = (fields.mean(0) > 0.5) & zone
        if not support.any():
            return None
        return cls(support, fields[:, support].mean(1).min())

    def missing(self, observed):
        gap = self.support & ~observed
        if observed[self.support].mean() >= self.low:
            gap[:] = False
        return gap


@dataclass
class Presence:
    groups: list
    classify: Callable
    learned: Coverage
    control: Coverage | None

    @classmethod
    def learn(cls, images, valid, seed):
        model = select(images, Blends.learn(images, valid, seed))
        if model is None:
            return None
        masks = [
            m
            for m in model.masks
            if any(loose_material(*v) for v in variability(images, [m]))
        ]
        if len(masks) < 2:
            return None
        return cls.build(images, valid, masks, seed)

    @classmethod
    def build(cls, images, valid, masks, seed):
        data = [*images, *valid]
        x = np.stack([describe(im) for im in data])
        groups = []
        for width in (1, 5):
            values = np.stack([hue(a, width) for a in x])
            for mask in masks:
                u = torch.from_numpy(values[:, mask])
                shares = fit(u[: len(images)], seed, 4)
                floor = torch.cat([shares(b) for b in u.split(12)]).amin(0)
                groups.append((width, mask, shares, floor))
        region = np.any(masks, 0)
        zone = dilate(region)
        train = torch.from_numpy(x[: len(images)].reshape(len(images), -1, x.shape[-1]))
        mean = train.mean((0, 1))
        std = train.std((0, 1)).clamp_min(0.01)
        known, labels = confident_labels(region, zone)
        net = learnsite(((train - mean) / std)[:, known], [labels], seed)
        if net is None:
            return None

        @torch.no_grad()
        def classify(a):
            return net((torch.from_numpy(a) - mean) / std).argmax(-1).numpy() > 0

        learned = Coverage.learn(np.stack([classify(a) for a in x]), zone)
        control = Coverage.learn(np.stack([saturation(im) for im in data]), zone)
        if learned is None:
            return None
        return cls(groups, classify, learned, control)

    def options(self, im, prior):
        outputs = dict.fromkeys(
            ("prior", "pixel", "pooled", "saturation", "coverage", "joint"), prior
        )
        if prior.any():
            return outputs
        x = describe(im)
        raw = np.zeros(x.shape[:2], bool)
        pooled = raw.copy()
        for width, mask, shares, floor in self.groups:
            if shortage(shares(torch.from_numpy(hue(x, width)[mask])), floor):
                dest = raw if width == 1 else pooled
                dest |= mask
        gap = self.learned.missing(self.classify(x))
        control = (
            self.control.missing(saturation(im)) if self.control else np.zeros_like(gap)
        )
        for name, mask in [
            ("pixel", raw),
            ("pooled", pooled),
            ("saturation", control),
            ("coverage", gap),
            ("joint", pooled | gap),
        ]:
            if mask.any():
                outputs[name] = resize(mask, prior.shape)
        return outputs


@dataclass
class Inspector:
    base: Previous
    presence: Presence | None

    @classmethod
    def learn(cls, sources, images, valid, seed):
        return cls(
            Previous.learn(sources, images, valid, seed),
            Presence.learn(images, valid, seed),
        )

    def predict(self, image):
        prior = self.base.predict(image)
        if self.presence is None:
            return prior
        return self.presence.options(image, prior)["joint"]

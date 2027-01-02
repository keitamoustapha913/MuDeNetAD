"""Recognize material from other learned regions inside an inventory."""

from collections.abc import Callable
from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from . import shared_surface_extent as previous
from .shared_blends import Blends, select
from .shared_portions import Portions, field, peaks


def features(im, shape):
    gray = cv.cvtColor(im, cv.COLOR_BGR2GRAY).astype("f")
    size = shape[::-1]
    color = cv.resize(im, size, interpolation=cv.INTER_AREA).astype("f")
    maps = [color, color[:, :, 2] - color[:, :, 1], color[:, :, 1] - color[:, :, 0]]
    for scale in [1, 3, 7]:
        resid = np.abs(gray - cv.GaussianBlur(gray, (0, 0), scale))
        maps.append(cv.resize(resid, size, interpolation=cv.INTER_AREA))
    x = np.dstack(maps)
    return np.dstack([cv.blur(x, (k, k)) for k in (1, 5, 11)])


@torch.random.fork_rng(devices=[])
def train(images, zone, other, seed):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    shapes = tuple(2 * i for i in zone.shape)
    rows = []
    for im in images:
        x = features(im, shapes)
        item = field(im) > 0
        pools = [
            np.flatnonzero(np.repeat(np.repeat(mask, 2, 0), 2, 1))
            for mask in (zone & item, zone & ~item, other)
        ]
        if any(len(pool) == 0 for pool in pools):
            return None
        rows.append(
            x.reshape(-1, x.shape[-1])[
                np.stack([rng.choice(pool, 1024) for pool in pools])
            ]
        )
    x = torch.from_numpy(np.stack(rows)).transpose(0, 1).reshape(3, -1, x.shape[-1])
    mean = x.mean((0, 1))
    std = x.std((0, 1)).clamp_min(0.01)
    x = (x - mean) / std
    net = nn.Sequential(
        nn.Linear(x.size(-1), 48),
        nn.SiLU(),
        nn.Linear(48, 24),
        nn.SiLU(),
        nn.Linear(24, 3),
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.004)
    for _ in range(500):
        p = net(x[:, torch.randint(x.size(1), (512,))])
        loss = F.cross_entropy(p.flatten(0, 1), torch.arange(3).repeat_interleave(512))
        opt.zero_grad()
        loss.backward()
        opt.step()
    area = np.repeat(np.repeat(zone, 2, 0), 2, 1)

    @torch.no_grad()
    def predict(im):
        maps = np.zeros((*shapes, 3), "f")
        v = torch.from_numpy(features(im, shapes)[area])
        maps[area] = net((v - mean) / std).softmax(-1).numpy()
        return maps[:, :, 2], maps[:, :, 0].sum()

    return predict


def clusters(field):
    n, labels = cv.connectedComponents((field > 0.5).astype("B"))
    for i in range(1, n):
        mask = labels == i
        yield mask, field[mask].sum()


def resize(mask, shape):
    return cv.resize(mask.astype("B"), shape[::-1], interpolation=cv.INTER_NEAREST) > 0


@dataclass
class Origin:
    part: Portions
    predict: Callable
    limit: float
    high: float

    @classmethod
    def learn(cls, images, valid, seed):
        model = select(images, Blends.learn(images, valid, seed))
        checks = []
        for part in Portions.learn(model, images, valid, seed):
            siblings = [m for m in model.masks if not (m & part.zone).any()]
            if not siblings:
                continue
            predict = train(images, part.zone, np.any(siblings, axis=0), seed)
            if predict is None:
                continue
            limit = high = 0
            for im in [*images, *valid]:
                f, h = predict(im)
                high = max(high, h)
                for _, v in clusters(f):
                    limit = max(limit, v)
            checks.append(cls(part, predict, limit, high))
        return checks

    def options(self, image, prior):
        outputs = dict.fromkeys(("prior", "add", "local", "area", "joint"), prior)
        zone = resize(self.part.zone, prior.shape)
        if prior[~zone].sum() > 0.1 * zone.sum():
            return outputs
        f, mass = self.predict(image)
        foreign = np.zeros_like(f, bool)
        for mask, v in clusters(f):
            if v > self.limit:
                foreign |= mask
        if foreign.any():
            mark = resize(foreign, prior.shape)
            outputs["add"] = prior | mark
            outputs["local"] = mark if prior[zone].mean() > 0.5 else outputs["add"]
        outputs["area"] = outputs["joint"] = outputs["local"]
        if not prior.any() and mass > self.high:
            outputs["area"] = zone
            if len(peaks(field(image), self.part.region)) < self.part.count:
                outputs["joint"] = zone
        return outputs


def options(checks, image, prior):
    results = {"prior": prior}
    for check in checks:
        for name, mask in check.options(image, prior).items():
            if name not in results or results[name] is prior:
                results[name] = mask
            elif mask is not prior:
                results[name] = results[name] | mask
    return results


@dataclass
class Inspector:
    base: previous.Inspector
    checks: list

    @classmethod
    def learn(cls, sources, images, valid, seed):
        return cls(
            previous.Inspector.learn(sources, images, valid, seed),
            Origin.learn(images, valid, seed),
        )

    def predict(self, image):
        prior = self.base.predict(image)
        return options(self.checks, image, prior)["joint"] if self.checks else prior

"""Learn to extend a partial surface warning from synthetic patches."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch
from torch import nn

from . import shared_cut_silhouette as silhouette
from .shared_cut_texture import ordered, regions
from .shared_landmark_filter import Inspector as BaseInspector


def window(m):
    y, x = np.where(m)
    i, j = np.clip(np.rint([y.mean(), x.mean()]), 16, 64).astype(int)
    return np.s_[i - 16 : i + 16, j - 16 : j + 16]


def feature(c, m):
    b = c.astype("f")
    a = cv.GaussianBlur(b, (0, 0), 2)
    h = cv.GaussianBlur(b, (0, 0), 6)
    f = np.dstack(
        [
            (b - a) / 10,
            (b - h) / 24,
            cv.blur(abs(b - cv.GaussianBlur(b, (0, 0), 1)), (5, 5)) / 2,
            m.astype("f"),
            (b - b[m].mean(0)) / 30,
        ]
    )
    return f[window(m)]


@torch.random.fork_rng(devices=[])
def fit(data, seed):
    torch.manual_seed(seed)
    x, y = map(np.stack, zip(*data))
    x = torch.from_numpy(x).permute(0, 3, 1, 2)
    y = torch.from_numpy(y).float()[:, None]
    net = nn.Sequential(
        nn.Conv2d(x.shape[1], 12, 3, padding=1),
        nn.SiLU(),
        nn.Conv2d(12, 12, 3, padding=2, dilation=2),
        nn.SiLU(),
        nn.Conv2d(12, 12, 3, padding=3, dilation=3),
        nn.SiLU(),
        nn.Conv2d(12, 12, 3, padding=2, dilation=2),
        nn.SiLU(),
        nn.Conv2d(12, 1, 1),
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.004)
    for i in range(600):
        ids = torch.randint(len(x), (16,))
        a = x[ids].rot90(i % 4, (-1, -2))
        b = y[ids].rot90(i % 4, (-1, -2))
        z = net(a)
        loss = nn.functional.binary_cross_entropy_with_logits(
            z, b, pos_weight=torch.tensor(5.0)
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval()


def patch(c, _donor, rng):
    y, x = rng.integers(16, 64, 2)
    dy, dx = np.ogrid[-y : 80 - y, -x : 80 - x]
    a, b = rng.uniform(3, 14, 2)
    noise = cv.resize(rng.standard_normal((23, 23)).astype("f"), (80, 80))
    rad = (dx / a) ** 2 + (dy / b) ** 2 + noise * 0.25
    m = rad < 1
    if not m.any():
        m[y, x] = True
    alpha = cv.GaussianBlur(m.astype("f"), (0, 0), rng.uniform(0.4, 1))[..., None]
    ref = c[m].mean(0) + rng.normal(0, 12, 3) + rng.uniform(-22, 22)
    shade = np.clip(dx / a, -1, 1) * rng.normal(0, 10) + np.clip(
        dy / b, -1, 1
    ) * rng.normal(0, 10)
    value = (
        ref
        + shade[..., None]
        + cv.resize(rng.standard_normal((35, 35, 3)).astype("f"), (80, 80))
        * rng.uniform(1, 7)
    )
    edit = np.clip(c * (1 - alpha) + alpha * value, 0, 255).astype("B")
    return edit, m


def examples(bank, seed):
    rng = np.random.default_rng(seed + 3000)
    rows = []
    for c in [c for role in ordered(bank) for c in bank[role]] * 3:
        edit, target = patch(c, c, rng)
        y, x = np.where(target)
        j = rng.integers(len(y))
        h, w = y[j], x[j]
        yy, xx = np.ogrid[-h : 80 - h, -w : 80 - w]
        m = yy * yy + xx * xx < rng.uniform(2, 7) ** 2
        rows.append((feature(edit, m), target[window(m)]))
    return rows


@torch.no_grad()
def logits(net, c, m):
    a = torch.tensor(feature(c, m)).permute(2, 0, 1)
    out = net(torch.stack([a.rot90(i, (-1, -2)) for i in range(4)]))[:, 0]
    result = np.full((80, 80), -30.0, "f")
    result[window(m)] = (
        torch.stack([p.rot90(-i) for i, p in enumerate(out)]).mean(0).numpy()
    )
    return result


def grow(field, initial, level):
    """Keep earlier pixels and only add regions touching the original warning."""
    _, labels = cv.connectedComponents((field > level).astype("B"))
    touching = np.unique(labels[initial])
    return initial | np.isin(labels, touching[touching > 0])


class Check(silhouette.Check):
    methods = ("prior", "original", "dilate", "strict", "joint")
    completion: nn.Module

    @classmethod
    def calibrate(cls, parts, net, bank, validation, seed):
        check = super().calibrate(parts, net, bank, validation, seed)
        check.completion = fit(examples(bank, seed), seed)
        return check

    def patches(self, role, c, z, w):
        signal = self.base.calibration.triggers(role, z)["joint"]
        if not signal.any() or self.gate is None:
            return
        for region, m in regions(z):
            if not (signal & region).any():
                continue
            accepted = self.gate.accept(c, m)
            if not accepted["joint"]:
                continue
            initial = cv.resize(region.astype("f"), (w, w)) > 0.5
            yield "original", initial
            if accepted["texture"]:
                for name in ("dilate", "strict", "joint"):
                    yield name, initial
                continue
            radius = round(w * 4 / 80)
            kernel = cv.getStructuringElement(
                cv.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1)
            )
            yield "dilate", cv.dilate(initial.astype("B"), kernel) > 0
            field = cv.resize(logits(self.completion, c, m), (w, w))
            yield "strict", grow(field, initial, -1)
            yield "joint", grow(field, initial, -3)


@dataclass
class Inspector:
    base: BaseInspector
    check: Check | None

    @classmethod
    def learn(cls, sources, images, valid, seed):
        return cls(
            BaseInspector.learn(sources, images, valid, seed),
            Check.learn(images, valid, seed),
        )

    def predict(self, image):
        prior = self.base.predict(image)
        return (
            prior if self.check is None else self.check.options(image, prior)["joint"]
        )

"""Find dark landmarks within repeated items and localize unusual darkening."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch
from torch import nn

from . import shared_center_heatmap as previous
from .shared_blends import Blends, select
from .shared_experts import groups
from .shared_portions import Portions


# Coordinates are relative to the 80 by 80 normalized item crops.
def detect(c):
    g = cv.cvtColor(c, cv.COLOR_BGR2GRAY).astype("f")
    y, x = np.ogrid[-40:40, -40:40]
    f = cv.blur(g, (7, 7))
    j, i = np.unravel_index(
        np.where(x * x + y * y < 30**2, f, np.inf).argmin(), f.shape
    )
    return np.array([j, i]), float(f[j, i])


def crop(c, p):
    j, i = p
    return c[j - 10 : j + 11, i - 10 : i + 11]


def inputs(c):
    return torch.tensor(np.stack(c), dtype=torch.float32).permute(0, 3, 1, 2) / 100 - 1


@torch.random.fork_rng(devices=[])
def train(patches, radius, seed):
    torch.manual_seed(seed)
    x = inputs(patches)
    net = nn.Sequential(
        nn.Conv2d(3, 12, 3, padding=1),
        nn.SiLU(),
        nn.Conv2d(12, 12, 3, padding=2, dilation=2),
        nn.SiLU(),
        nn.Conv2d(12, 12, 3, padding=3, dilation=3),
        nn.SiLU(),
        nn.Conv2d(12, 1, 1),
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.004)
    grid = torch.arange(-10, 11)
    for step in range(350):
        batch = x[torch.randint(len(x), (24,))].rot90(step % 4, (-1, -2))
        ctr = torch.randn(24, 2, 1, 1) * radius * 0.35
        axes = (torch.rand(24, 2, 1, 1) * 0.8 + 0.45) * radius
        noise = (
            nn.functional.interpolate(
                torch.randn(24, 1, 8, 8), size=(21, 21), mode="bilinear"
            )
            * 0.4
        )
        xy = torch.stack(torch.meshgrid(grid, grid, indexing="ij"))
        mask = ((((xy - ctr) / axes) ** 2).sum(1, keepdim=True) + noise < 1).float()
        mask[:6] = 0
        alpha = nn.functional.avg_pool2d(mask, 3, 1, 1)
        depth = torch.rand(24, 1, 1, 1) * 0.6 + 0.3
        edited = (batch + 1) * (1 - depth * alpha) - 1
        loss = nn.functional.binary_cross_entropy_with_logits(net(edited), mask)
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval()


def render(raw, point, width):
    small = np.zeros((80, 80), "f")
    crop(small, point)[:] = raw
    return cv.resize(small, (width, width)) > 0.5


@dataclass
class Landmark:
    template: np.ndarray
    floor: float
    net: nn.Module
    peak: float

    @classmethod
    def learn(cls, row, valid, seed):
        if len(row) < 16 or not valid:
            return None
        pts, v = map(np.stack, zip(*map(detect, row), strict=True))
        distance = np.linalg.norm(pts - np.median(pts, 0), axis=1)
        radius = np.median(distance)
        # A typical landmark must stay within one patch radius of its median position.
        if radius > 10:
            return None
        patches = [
            crop(c, p)
            for c, p, d in zip(row, pts, distance, strict=True)
            if d <= radius
        ]
        avg = np.median(patches, 0).astype("B")
        _, m = cv.threshold(
            cv.cvtColor(avg, cv.COLOR_BGR2GRAY),
            0,
            1,
            cv.THRESH_BINARY_INV + cv.THRESH_OTSU,
        )
        if not m.any() or m[[0, -1]].any() or m[:, [0, -1]].any():
            return None
        net = train(patches, np.sqrt(m.sum() / np.pi), seed)
        points, values = zip(*map(detect, valid), strict=True)
        refs = [
            crop(c, p) for c, p in zip([*row, *valid], [*pts, *points], strict=True)
        ]
        with torch.no_grad():
            peak = float(net(inputs(refs)).max())
        return cls(m.astype(bool), min(float(v.min()), min(values)), net, peak)

    @torch.no_grad()
    def options(self, c, width):
        point, value = detect(c)
        patch = crop(c, point)
        z = self.net(inputs([patch]))[0, 0].numpy()
        result = {}
        if z.max() > self.peak:
            result["neural"] = render(z > 0, point, width)
        if value < self.floor:
            direct = cv.cvtColor(patch, cv.COLOR_BGR2GRAY) < self.floor
            result["dark"] = render(direct, point, width)
            result["template"] = render(self.template, point, width)
            result["free"] = render(z > -1, point, width)
            result["joint"] = render(self.template & (z > -1), point, width)
        return result


def collect(images, parts):
    bank = {}
    for im in images:
        for role, crops in groups(im, parts):
            bank.setdefault(role, []).extend(c[-1] for c in crops)
    return bank


@dataclass
class Check:
    parts: list
    models: dict

    @classmethod
    def learn(cls, images, valid, seed):
        regions = select(images, Blends.learn(images, valid, seed))
        parts = Portions.learn(regions, images, valid, seed)
        if not parts:
            return None
        train_bank = collect(images, parts)
        val = collect(valid, parts)
        models = {}
        for r, row in train_bank.items():
            model = Landmark.learn(row, val.get(r, []), seed)
            if model is not None:
                models[r] = model
        return cls(parts, models) if models else None

    def options(
        self,
        image,
        prior,
        *,
        names=("prior", "neural", "dark", "template", "free", "joint"),
    ):
        out = dict.fromkeys(names, prior)
        if prior.any():
            return out
        for role, crops in groups(image, self.parts):
            if role not in self.models:
                continue
            for x, y, w, c in crops:
                for key, m in self.models[role].options(c, w).items():
                    if out[key] is prior:
                        out[key] = prior.copy()
                    out[key][y : y + w, x : x + w] |= m
        return out


@dataclass
class Inspector:
    base: previous.Inspector
    check: Check | None

    @classmethod
    def learn(cls, sources, images, valid, seed):
        return cls(
            previous.Inspector.learn(sources, images, valid, seed),
            Check.learn(images, valid, seed),
        )

    def predict(self, image):
        prior = self.base.predict(image)
        return (
            prior if self.check is None else self.check.options(image, prior)["joint"]
        )

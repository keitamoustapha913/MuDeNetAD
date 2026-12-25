"""Estimate a range of possible connections and look for color-independent evidence."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch
from torch import nn

from .material_span import Span
from .span_profile import profile


def supports(mask, bounds):
    lo, hi = bounds
    result = []
    for end in (mask[:, : lo - 2], mask[:, hi + 2 :]):
        ys = np.where(end)[0]
        if not len(ys):
            return None
        a, b = np.percentile(ys, [1, 99])
        result.append([b - a + 1, (a + b) / 2])
    return np.array(result)


def baseline(ends):
    return np.linspace(*ends[:, 1], 161)


@dataclass
class Range:
    net: nn.Module
    scale: float

    @classmethod
    def fit(cls, gap, seed, *, shuffle=False):
        data = []
        for mask in gap.span.samples:
            ends = supports(mask, gap.span.bounds)
            if ends is None:
                continue
            center = profile(mask[:, gap.section], gap.width)[1] * gap.width
            data.append((ends[:, 0], center - baseline(ends)[gap.section]))
        sizes, targets = map(np.stack, zip(*data, strict=True))
        if shuffle:
            sizes = np.random.default_rng(seed).permutation(sizes)
        scale = float(sizes.mean())
        x = torch.tensor(sizes / scale, dtype=torch.float32)
        y = torch.tensor(targets / scale, dtype=torch.float32)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            net = nn.Sequential(
                nn.Linear(2, 32),
                nn.SiLU(),
                nn.Linear(32, 32),
                nn.SiLU(),
                nn.Linear(32, 2 * y.shape[1]),
            )
            opt = torch.optim.AdamW(net.parameters(), lr=0.005)
            q = torch.tensor([0.01, 0.99])[None, :, None]
            for _ in range(500):
                i = torch.randint(len(x), (128,))
                diff = y[i, None] - net(x[i]).reshape(len(i), 2, -1)
                loss = torch.maximum(q * diff, (q - 1) * diff).mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
        return cls(net.eval(), scale)

    @torch.no_grad()
    def predict(self, ends, gap):
        z = torch.tensor(ends[:, 0] / self.scale, dtype=torch.float32)
        limits = self.net(z).numpy().reshape(2, -1) * self.scale
        lo, hi = gap.span.bounds
        x = np.arange(lo, hi)
        return (
            baseline(ends)[lo:hi]
            + np.stack(
                [np.interp(x, np.arange(161)[gap.section], line) for line in limits]
            )
            + np.array([[-1], [1]]) * gap.width / 2
        )


def texture(image, frame, section, width):
    # Normalize local contrast so absolute material brightness is unavailable.
    gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
    v, u = np.mgrid[-frame.half : frame.half + 1, section]
    grid = frame.origin + u[..., None] * frame.axis / 160 + v[..., None] * frame.normal
    raw = cv.remap(gray, np.float32(grid), None, cv.INTER_LINEAR).astype(np.float32)
    k = round(width) * 2 + 1
    mu = cv.blur(raw, (k, k))
    sd = np.sqrt(np.maximum(0, cv.blur(raw**2, (k, k)) - mu**2))
    return (raw - mu) / (sd + 1)


@dataclass
class Texture:
    net: nn.Module
    threshold: float

    @classmethod
    def learn(cls, gap, train, val, rows, seed):
        data = np.stack(
            [
                texture(
                    im,
                    Span.locate(gap.span.centers, row[:-1, :2], gap.span.half),
                    gap.section,
                    gap.width,
                )
                for im, row in zip(train, rows["train"], strict=True)
            ]
        )
        x = torch.tensor(data[:, None])
        labels = torch.tensor(gap.span.samples[:, :, gap.section], dtype=torch.float32)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            net = nn.Sequential(
                nn.Conv2d(1, 8, (7, 3), padding=(3, 1)),
                nn.SiLU(),
                nn.Conv2d(8, 8, (7, 3), padding=(3, 1)),
                nn.SiLU(),
                nn.Conv2d(8, 1, 1),
            )
            opt = torch.optim.AdamW(net.parameters(), lr=0.008)
            for _ in range(350):
                i = torch.randint(len(x), (8, 1, 1))
                y = (
                    torch.randint(0, x.shape[2] - 32, (8, 1, 1))
                    + torch.arange(32)[None, :, None]
                )
                u = (
                    torch.randint(0, x.shape[3] - 32, (8, 1, 1))
                    + torch.arange(32)[None, None, :]
                )
                crop = x[i, 0, y, u][:, None]
                target = labels[i, y, u]
                score = net(crop)[:, 0]
                loss = nn.functional.binary_cross_entropy_with_logits(score, target)
                opt.zero_grad()
                loss.backward()
                opt.step()
        model = cls(net.eval(), 0.0)
        model.threshold = min(
            model.predict(im, gap.sample(im, row)[0], gap).sum()
            for im, row in zip(val, rows["val"], strict=True)
        )
        return model

    @torch.no_grad()
    def predict(self, image, frame, gap, *, section=None):
        z = texture(image, frame, section or gap.section, gap.width)
        return self.net(torch.tensor(z)[None, None])[0, 0].numpy() > 0


@dataclass
class Paths:
    gap: object
    learned: Range
    shuffled: Range
    texture: Texture

    @classmethod
    def learn(cls, gap, train, val, rows, seed):
        if min(gap.span.samples[:, :, gap.section].shape[1:]) <= 32:
            return None
        if not any(supports(m, gap.span.bounds) is not None for m in gap.span.samples):
            return None
        return cls(
            gap,
            Range.fit(gap, seed),
            Range.fit(gap, seed, shuffle=True),
            Texture.learn(gap, train, val, rows, seed),
        )

    def masks(self, image, row):
        frame, mask = self.gap.sample(image, row)
        lo, hi = self.gap.span.bounds
        if np.median(mask[:, lo:hi].sum(0)) > 0:
            return {}
        ends = supports(mask, self.gap.span.bounds)
        if ends is None:
            return {}
        shape = image.shape[:2]
        yy = np.arange(len(mask))[:, None]
        out = {}
        for name, model in (
            ("range", self.learned),
            ("unpaired", self.shuffled),
            ("straight", None),
        ):
            if model is None:
                low, high = (
                    baseline(ends)[lo:hi]
                    + np.array([[-1], [1]]) * np.linspace(*ends[:, 0], 161)[lo:hi] / 2
                )
            else:
                low, high = model.predict(ends, self.gap)
            patch = np.zeros_like(mask)
            patch[:, lo:hi] = (yy >= low) & (yy <= high)
            out[name] = frame.project(shape, patch)
        evidence = self.texture.predict(image, frame, self.gap)
        out["path"] = out["range"]
        if self.texture.threshold > 0 and evidence.sum() >= self.texture.threshold:
            out["path"] = np.zeros(shape, bool)
            patch = np.zeros_like(mask)
            patch[:, lo:hi] = self.texture.predict(
                image, frame, self.gap, section=slice(lo, hi)
            )
            out["recolored"] = frame.project(shape, patch)
        return out

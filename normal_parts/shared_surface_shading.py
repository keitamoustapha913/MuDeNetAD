"""Learn localized shading changes and check fine texture around their edges."""

from dataclasses import dataclass
from itertools import chain

import cv2 as cv
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .shared_experts import groups
from .shared_fragment_match import Inspector as Previous
from .shared_surface_swap import Blends, Portions, select


def inputs(ims):
    x = torch.tensor(np.stack(ims), dtype=torch.float32).permute(0, 3, 1, 2) / 127.5 - 1
    return torch.cat(
        [
            x,
            (x - F.avg_pool2d(x, 5, 1, 2, count_include_pad=False)) * 5,
            (x - F.avg_pool2d(x, 17, 1, 8, count_include_pad=False)) * 2,
        ],
        1,
    )


def edit(c, rng, mode="tear"):
    """Simulate uneven shading inside a rough cut or a depression."""
    h, w = c.shape[:2]
    limit = 0.30 * h
    theta = rng.uniform(-np.pi, np.pi)
    r = rng.uniform(0, limit)
    y, x = h // 2 + np.sin(theta) * r, w // 2 + np.cos(theta) * r
    yy, xx = np.ogrid[-y : h - y, -x : w - x]
    theta = rng.uniform(-np.pi, np.pi)
    a, b = rng.uniform(4, 15), rng.uniform(2, 9)
    u = (xx * np.cos(theta) + yy * np.sin(theta)) / a
    v = (yy * np.cos(theta) - xx * np.sin(theta)) / b

    def noise(k):
        return cv.resize(rng.standard_normal((k, k)).astype("f"), (w, h))

    radius = (
        (u * u + v * v) ** 0.5
        + rng.uniform(0.05, 0.25) * noise(25)
        + rng.uniform(0.02, 0.15) * noise(49)
    )
    m = (radius < 1).astype("f")
    smooth = cv.GaussianBlur(m, (5, 5), rng.uniform(0.4, 1.3))
    base = cv.blur(c.astype("f"), (11, 11))
    angle = rng.uniform(-np.pi, np.pi)
    depth = np.maximum(0, 1 - radius) ** 0.5
    slope = np.clip(v * np.cos(angle) + u * np.sin(angle), -1, 1)
    dark = rng.uniform(0.25, 0.9)
    if mode == "pit":
        delta = -dark * depth + rng.uniform(0.05, 0.4) * slope
    elif mode == "tear":
        delta = rng.uniform(-0.45, 0.45) + rng.uniform(0.25, 0.8) * slope
    else:
        raise ValueError(mode)
    texture = noise(40) * rng.uniform(0, 10)
    cover = base * (1 + delta[:, :, None]) + rng.normal(0, 8, 3) + texture[:, :, None]
    alpha = smooth[:, :, None]
    return np.clip(c * (1 - alpha) + cover * alpha, 0, 255).astype("B"), m


@torch.random.fork_rng(devices=[])
def train(row, seed, mode="tear", steps=500):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = nn.Sequential(
        nn.Conv2d(9, 16, 5, 2, 2),
        nn.SiLU(),
        nn.Conv2d(16, 16, 3, padding=1),
        nn.SiLU(),
        nn.Conv2d(16, 16, 3, padding=2, dilation=2),
        nn.SiLU(),
        nn.Conv2d(16, 16, 3, padding=3, dilation=3),
        nn.SiLU(),
        nn.Conv2d(16, 1, 1),
    )
    opt = torch.optim.AdamW(model.parameters(), lr=0.004)
    for step in range(steps):
        x, y = zip(
            *(
                edit(np.rot90(row[i], step % 4), rng, mode)
                for i in rng.integers(len(row), size=10)
            ),
            strict=True,
        )
        p = model(inputs(x))[:, 0]
        t = torch.tensor(np.stack(y)[:, ::2, ::2])
        loss = F.binary_cross_entropy_with_logits(p, t, pos_weight=torch.tensor(5.0))
        opt.zero_grad()
        loss.backward()
        opt.step()
    return model.eval()


@torch.no_grad()
def response(model, row):
    """Align the four quarter-turn scores before averaging."""

    def batch(x):
        z = inputs(x)
        return np.stack(
            [
                model(z.rot90(k, (-2, -1)))[:, 0].rot90(-k, (-2, -1)).numpy()
                for k in range(4)
            ],
            1,
        ).mean(1)

    return np.concatenate([batch(row[i : i + 12]) for i in range(0, len(row), 12)])


def candidates(image, score):
    y, x = np.ogrid[-20:20, -20:20]
    interior = x * x + y * y < 16**2
    n, labels = cv.connectedComponents(((score > 0) & interior).astype("B"))
    if n <= 1:
        return
    pixels = image.astype("f")
    residual = np.linalg.norm(pixels - cv.GaussianBlur(pixels, (0, 0), 0.9), axis=2)
    detail = cv.resize(residual, (40, 40), interpolation=cv.INTER_AREA)
    for i in range(1, n):
        mask = labels == i
        if mask.sum() < 3:
            continue
        neighborhood = cv.dilate(mask.astype("B"), np.ones((3, 3), "B")) > 0
        strength = score[mask].mean()
        texture = detail[neighborhood].mean()
        yield mask, np.array([strength, texture, strength * texture])


def limits(images, scores):
    rows = [
        v for im, z in zip(images, scores, strict=True) for _, v in candidates(im, z)
    ]
    return np.max(rows, axis=0) if rows else np.full(3, np.inf)


def parts_for(images, valid, seed):
    return Portions.learn(
        select(images, Blends.learn(images, valid, seed)), images, valid, seed
    )


def collect(images, parts):
    rows = {}
    for im in images:
        for role, crops in groups(im, parts):
            rows.setdefault(role, []).extend(c[-1] for c in crops)
    return rows


@dataclass
class Review:
    parts: list
    net: nn.Module
    thresholds: dict
    extended: dict | None = None

    @classmethod
    def learn(cls, images, valid, seed):
        parts = parts_for(images, valid, seed)
        if not parts:
            return None
        rows = collect(images, parts)
        if not rows:
            return None
        net = train([im for bank in rows.values() for im in bank], seed)
        held = collect(valid, parts)
        thresholds = {}
        for role, bank in rows.items():
            known = bank + held.get(role, [])
            thresholds[role] = limits(known, response(net, known))
        return cls(parts, net, thresholds)

    def calibrate(self, extra):
        """Increase the joint limit if any additional healthy item exceeds it."""
        self.extended = {role: limit[2] for role, limit in self.thresholds.items()}
        for role, images in collect(extra, self.parts).items():
            if role not in self.extended or not images:
                continue
            for image, z in zip(images, response(self.net, images), strict=True):
                for _, values in candidates(image, z):
                    self.extended[role] = max(self.extended[role], values[2])

    def decisions(self, role, image, z):
        limit = self.thresholds[role]
        cutoff = limit[2] if self.extended is None else self.extended[role]
        for mask, values in candidates(image, z):
            yield mask, (*list(values > limit), values[2] > cutoff)

    def options(self, image, prior):
        result = dict.fromkeys(
            ("prior", "neural", "texture", "combined", "calibrated"), prior
        )
        if prior.any():
            return result
        for role, crops in groups(image, self.parts):
            if role not in self.thresholds or not crops:
                continue
            scores = response(self.net, [c[-1] for c in crops])
            for (x, y, w, c), z in zip(crops, scores, strict=True):
                for mask, flags in self.decisions(role, c, z):
                    for name, accepted in zip(
                        ("neural", "texture", "combined", "calibrated"),
                        flags,
                        strict=True,
                    ):
                        if accepted:
                            if result[name] is prior:
                                result[name] = prior.copy()
                            result[name][y : y + w, x : x + w] |= (
                                cv.resize(mask.astype("f"), (w, w)) > 0.5
                            )
        return result


@dataclass
class Inspector:
    base: Previous
    review: Review | None

    @classmethod
    def learn(cls, sources, images, valid, seed, *, extra=()):
        review = Review.learn(images[:96], valid, seed)
        if review is not None:
            extra = list(extra)
            review.calibrate(chain(images[96:], extra))
        base = Previous.learn(sources, images, valid, seed, extra=extra)
        return cls(base, review)

    def predict(self, image):
        prior = self.base.predict(image)
        return (
            prior
            if self.review is None
            else self.review.options(image, prior)["calibrated"]
        )

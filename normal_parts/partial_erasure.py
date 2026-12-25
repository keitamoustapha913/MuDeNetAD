"""Learn to localize removed fragments using normal repeated components."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch
from torch.nn import functional as F

from .discontinuity import SurfaceNet
from .landmark_support import field
from .surface_envelope import grow


def instances(images, table):
    parts = []
    for i, im in enumerate(images):
        fg = field(table, im) > 0.5
        _, labels, stats, centers = cv.connectedComponentsWithStats(fg.astype("uint8"))
        for j in np.flatnonzero(stats[1:, 4] >= 32) + 1:
            x, y, w, h, area = stats[j]
            pts = np.column_stack(np.where(labels[y : y + h, x : x + w] == j))[:, ::-1]
            axis = np.linalg.eigh(np.cov(pts.T))[1][:, -1]
            parts.append((i, centers[j], axis, area))
    if not parts:
        return []
    sizes = np.array([p[3] for p in parts])
    typical = np.median(sizes[sizes > np.percentile(sizes, 75) / 2])
    return [p for p in parts if 0.75 * typical < p[3] < 1.25 * typical]


def sample(im, background, center, axis, area, rng, erase):
    # Work in units of the estimated normal component size.
    radius = np.sqrt(area)
    side = 96
    angle = rng.uniform(-np.pi, np.pi)
    matrix = cv.getRotationMatrix2D(tuple(center), np.degrees(angle), 24 / radius)
    matrix[:, 2] += side / 2 - center + rng.uniform(-12, 12, 2)
    image = cv.warpAffine(im, matrix, (side, side), borderMode=cv.BORDER_REFLECT)
    if not erase:
        return image, np.zeros((side, side), "f")
    reference = cv.warpAffine(
        background, matrix, (side, side), borderMode=cv.BORDER_REFLECT
    )
    delta = matrix[:, :2] @ axis
    delta /= np.linalg.norm(delta)
    delta *= rng.choice([-1, 1])
    origin = matrix @ np.r_[center, 1]
    y, x = np.ogrid[:side, :side]
    u = (x - origin[0]) * delta[0] + (y - origin[1]) * delta[1]
    v = (x - origin[0]) * delta[1] - (y - origin[1]) * delta[0]
    start = rng.uniform(-5, 21)
    region = (u > start) & (u < 44) & (np.abs(v) < rng.uniform(9, 17))
    alpha = cv.GaussianBlur(region.astype("f"), (5, 5), rng.uniform(0.4, 1.3))
    diff = np.linalg.norm(image.astype("f") - reference, axis=2)
    target = alpha * np.clip((diff - 25) / 35, 0, 1)
    fill = np.clip(reference.astype("f") + rng.uniform(-4, 4), 0, 255)
    changed = image + (fill - image) * alpha[:, :, None]
    return np.uint8(changed), target


@dataclass
class Erasure:
    net: SurfaceNet
    scale: float
    limits: dict

    @classmethod
    def learn(cls, train, val, table, seed, steps=900):
        parts = instances(train, table)
        if not parts:
            return None
        background = np.uint8(np.median(train[::8], axis=0))
        rng = np.random.default_rng(seed)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            net = SurfaceNet().to(memory_format=torch.channels_last)
            opt = torch.optim.AdamW(net.parameters(), lr=0.003)
            for step in range(steps):
                if step == steps * 4 // 5:
                    opt.param_groups[0]["lr"] = 0.0006
                batch = []
                for j, k in enumerate(rng.integers(len(parts), size=10)):
                    i, center, axis, area = parts[k]
                    batch.append(
                        sample(train[i], background, center, axis, area, rng, j % 3)
                    )
                inputs, targets = map(np.stack, zip(*batch, strict=True))
                logits = net(torch.from_numpy(inputs))
                y = F.avg_pool2d(torch.from_numpy(targets), 2)
                loss = F.binary_cross_entropy_with_logits(
                    logits, y, pos_weight=torch.tensor(5.0)
                )
                opt.zero_grad()
                loss.backward()
                opt.step()
        model = cls(net.eval(), 24 / np.sqrt(np.median([p[3] for p in parts])), {})
        peaks = np.stack([[f.max() for f in model.fields(im)] for im in val])
        model.limits = {
            str(q): np.quantile(peaks, q, axis=0).tolist() for q in (0.9, 0.98, 1.0)
        }
        return model

    def fields(self, image):
        small = cv.resize(image, None, fx=self.scale, fy=self.scale)
        z = self.net.raw(small)
        return z, cv.blur(z, (3, 3)), cv.blur(z, (7, 7))

    def masks(self, image):
        fields = self.fields(image)
        return {
            q: grow(
                fields[0],
                np.logical_or.reduce(
                    [f > t for f, t in zip(fields, limits, strict=True)]
                ),
                image.shape[:2],
            )
            for q, limits in self.limits.items()
        }


def restrict(logits, proposal, region, visible):
    """Only retain erasures within an underweight region."""
    scores = cv.resize(logits, region.shape[1::-1])
    selected = proposal & region
    return {
        "region": selected,
        "hidden": selected & ~visible,
        "positive": selected & (scores > 0),
        "one": selected & (scores > 1),
        "two": selected & (scores > 2),
    }


@dataclass
class Underweight:
    model: Erasure
    mass: object
    limit: float

    @classmethod
    def learn(cls, train, val, mass, seed):
        assignment = mass.assignments["learned"]
        minimum = min(assignment.observe(*mass.features(im))[1].min() for im in val)
        model = Erasure.learn(train, val, mass.table, seed)
        return cls(model, mass, float(min(minimum, assignment.low))) if model else None

    @property
    def limits(self):
        return self.model.limits

    def masks(self, image):
        assignment = self.mass.assignments["learned"]
        offset, values = self.mass.features(image)
        labels, ratios = assignment.observe(offset, values)
        if ratios.min() >= self.limit:
            return {}
        region = labels == ratios.argmin() + 1
        fields = self.model.fields(image)
        peaks = np.logical_or.reduce(
            [f > t for f, t in zip(fields, self.model.limits["0.9"], strict=True)]
        )
        proposal = grow(fields[0], peaks, image.shape[:2])
        return restrict(fields[0], proposal, region, values > 0)


@dataclass
class ErasureFallback:
    """Check underweight repeated components when earlier stages have no warning."""

    prior: object
    detector: Underweight | None

    @classmethod
    def learn(cls, train, val, seed):
        from .recolored_parts import SurplusFallback

        prior = SurplusFallback.learn(train, val, seed)
        if prior.surplus is None:
            return cls(prior, None)
        return cls(
            prior, Underweight.learn(train, val, prior.surplus.counts.mass, seed)
        )

    def predict(self, image):
        mask = self.prior.predict(image)
        if self.detector is None or mask.any():
            return mask
        return self.detector.masks(image).get("positive", mask)

"""Learn whether a small patch fits the local distribution of normal appearances."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch
from torch import nn

from .surface_envelope import grow


def perturb(index, shape, radius):
    """Allow a patch to match nearby contexts without crossing a row boundary."""
    h, w = shape
    dx, dy = torch.randint(-radius, radius + 1, (2, len(index)))
    x = (index % w + dx).clamp(0, w - 1)
    y = (index // w + dy).clamp(0, h - 1)
    return y * w + x


def features(image):
    color = image.astype("f")
    b, g, r = cv.split(color)
    lum = cv.cvtColor(color, cv.COLOR_BGR2GRAY)
    planes = np.dstack(
        (
            lum,
            r - g,
            g - b,
            abs(lum - cv.blur(lum, (5, 5))),
            abs(lum - cv.blur(lum, (17, 17))),
        )
    )
    squares = planes * planes
    fields = []
    for n in (9, 25):
        mean = cv.blur(planes, (n, n))[2::4, 2::4]
        variance = cv.blur(squares, (n, n))[2::4, 2::4] - mean**2
        fields.extend((mean, np.sqrt(np.maximum(variance, 0))))
    return np.dstack(fields)


@dataclass
class Compatibility:
    net: object
    center: np.ndarray
    scale: np.ndarray
    context: np.ndarray
    limits: dict

    @classmethod
    def learn(cls, train, val, seed, *, jitter=0):
        x = np.stack([features(im) for im in train[::3]])
        center = x.mean((0, 1, 2), dtype=np.float64).astype("f")
        scale = x.std((0, 1, 2), dtype=np.float64).astype("f") + 0.01
        x = (x - center) / scale
        context = np.dstack((x.mean(0), x.std(0)))
        n = x.shape[-1]
        z = torch.from_numpy(x.reshape(-1, n))
        conditions = torch.from_numpy(context.reshape(-1, 2 * n))
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            net = nn.Sequential(
                nn.Linear(3 * n, 96),
                nn.SiLU(),
                nn.Linear(96, 64),
                nn.SiLU(),
                nn.Linear(64, 1),
            )
            opt = torch.optim.AdamW(net.parameters(), lr=0.004)
            for i in range(1600):
                if i == 1300:
                    opt.param_groups[0]["lr"] = 0.0006
                j = torch.randint(len(z), (768,))
                v = z[j]
                where = j % len(conditions)
                if jitter:
                    where = perturb(where, context.shape[:2], jitter)
                ctx = conditions[where]
                # Real patches in another context and inconsistent local features.
                shifted = v.roll(1, 0)
                mixed = torch.where(torch.rand_like(v) < 0.25, shifted, v)
                trials = torch.cat((v, v, shifted, mixed))
                logits = net(torch.cat((trials, ctx.repeat(4, 1)), 1)).flatten()
                a, b = logits.chunk(2)
                loss = (
                    nn.functional.softplus(a).mean() + nn.functional.softplus(-b).mean()
                )
                opt.zero_grad()
                loss.backward()
                opt.step()
        obj = cls(net.eval(), center, scale, context, {})
        peaks = np.array([obj.field(im).max() for im in val])
        obj.limits = {str(q): float(np.quantile(peaks, q)) for q in (0.90, 0.98, 1.0)}
        return obj

    @torch.no_grad()
    def field(self, image):
        patch = (features(image) - self.center) / self.scale
        v = np.dstack((patch, self.context))
        return cv.blur(self.net(torch.from_numpy(v)).numpy()[..., 0], (3, 3))

    def masks(self, image):
        return self.project(self.field(image), image.shape[:2])

    def project(self, field, shape):
        return {
            key: grow(field, field > limit, shape) for key, limit in self.limits.items()
        }


@dataclass
class LocalCompatibility:
    model: Compatibility
    baseline: np.ndarray
    limits: dict

    @classmethod
    def learn(cls, train, val, seed, *, jitter=0):
        model = Compatibility.learn(train, val, seed, jitter=jitter)
        # Exclude images used to fit the patch network.
        fields = np.stack([model.field(im) for im in train[1::3]])
        baseline = cv.dilate(
            np.quantile(fields, 0.99, axis=0).astype("f").clip(0),
            np.ones((5, 5), np.uint8),
        )
        peaks = np.array([(model.field(im) - baseline).max() for im in val])
        return cls(
            model,
            baseline,
            {str(q): float(np.quantile(peaks, q)) for q in (0.90, 0.98, 1.0)},
        )

    def masks(self, image):
        return self.project(self.model.field(image), image.shape[:2])

    def project(self, field, shape):
        score = field - self.baseline
        return {
            key: grow(field - 0.5 * self.baseline, score > limit, shape)
            for key, limit in self.limits.items()
        }


@dataclass
class PatchFallback:
    """Ask the patch network for a mask only when the shared detector is quiet."""

    prior: object
    patches: LocalCompatibility

    @classmethod
    def learn(cls, train, val, seed, *, jitter=3):
        from .material_exchange import ExchangeDetector

        return cls(
            ExchangeDetector.learn(train, val, seed),
            LocalCompatibility.learn(train, val, seed, jitter=jitter),
        )

    def predict(self, image, *, threshold="0.98", local=True):
        prior = self.prior.predict(image, guard=True)
        if prior.any():
            return prior
        detector = self.patches if local else self.patches.model
        return detector.masks(image)[threshold]

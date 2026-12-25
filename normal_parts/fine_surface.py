"""Learn narrow defects with a fine-scale contrast channel and normal local context."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch
from torch.nn import functional as F

from .discontinuity import SurfaceNet
from .surface_envelope import grow


def input_planes(image):
    gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY).astype("f")
    residual = gray - cv.GaussianBlur(gray, (7, 7), 1.6)
    return (
        np.dstack(
            (gray, 128 + residual * 4, 128 + (gray - cv.blur(gray, (11, 11))) * 2)
        )
        .clip(0, 255)
        .astype("uint8")
    )


def damage(crop, rng):
    n = len(crop)
    start = rng.integers(n // 4, 3 * n // 4, 2)
    angle = rng.uniform(0, np.pi)
    tangent = np.array([np.cos(angle), np.sin(angle)])
    normal = np.array([-tangent[1], tangent[0]])
    length = rng.uniform(3, n / 2)
    x = np.linspace(-length, length, 7)
    offset = np.cumsum(rng.normal(0, 1.3, 7))
    points = np.rint(start + x[:, None] * tangent + offset[:, None] * normal).astype(
        "i"
    )
    mask = np.zeros((n, n), "f")
    width = int(rng.integers(1, 5))
    cv.polylines(mask, [points], False, 1, width)
    light = np.zeros_like(mask)
    shift = np.rint(normal * (width + 1) * rng.choice([-1, 1])).astype("i")
    cv.polylines(light, [points + shift], False, 1, width)
    change = mask * rng.uniform(25, 150) - light * rng.uniform(0, 80)
    change = cv.GaussianBlur(change, (5, 5), rng.uniform(0.4, 1.3)) * rng.choice(
        [-1, 1]
    )
    edited = np.uint8(np.clip(crop + change[..., None], 0, 255))
    return edited, np.maximum(mask, light)


@dataclass
class FineSurface:
    reference: np.ndarray
    net: SurfaceNet
    limits: dict

    @classmethod
    def learn(cls, train, val, seed):
        planes = np.stack([input_planes(im) for im in train[::4]])
        mean = planes.mean(0, dtype="f")
        variation = planes.std(0, dtype="f")
        reference = (
            np.dstack((mean[:, :, 0], variation[:, :, 0] * 2, variation[:, :, 1] * 2))
            .clip(0, 255)
            .astype("uint8")
        )
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            net = SurfaceNet(6).to(memory_format=torch.channels_last)
            opt = torch.optim.AdamW(net.parameters(), lr=0.003)
            rng = np.random.default_rng(seed)
            inputs = np.empty((18, 64, 64, 6), np.uint8)
            truth = np.empty((18, 64, 64), "f")
            for step in range(900):
                if step == 720:
                    opt.param_groups[0]["lr"] = 0.0006
                for i, (k, y, x) in enumerate(
                    rng.integers(
                        [len(train), train.shape[1] - 63, train.shape[2] - 63],
                        size=(len(inputs), 3),
                    )
                ):
                    z = np.s_[y : y + 64, x : x + 64]
                    crop = train[k][z]
                    if i % 3:
                        crop, truth[i] = damage(crop, rng)
                    else:
                        truth[i] = 0
                    inputs[i, :, :, :3] = input_planes(crop)
                    inputs[i, :, :, 3:] = reference[z]
                prediction = net(torch.from_numpy(inputs))
                loss = F.binary_cross_entropy_with_logits(
                    prediction,
                    F.avg_pool2d(torch.from_numpy(truth), 2),
                    pos_weight=torch.tensor(5.0),
                )
                opt.zero_grad()
                loss.backward()
                opt.step()
        model = cls(reference, net.eval(), {})
        peaks = np.stack([[v.max() for v in model.fields(im)] for im in val])
        model.limits = {
            str(q): np.quantile(peaks, q, axis=0).tolist() for q in (0.9, 0.98, 1.0)
        }
        return model

    def fields(self, image):
        raw = self.net.raw(np.dstack((input_planes(image), self.reference)))
        return raw, cv.blur(raw, (3, 3)), cv.blur(raw, (7, 7))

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


def consistent_regions(fields):
    """Score each positive region by its weakest total across four orientations."""
    fields = np.stack(fields)
    mean = fields.mean(0)
    count, labels = cv.connectedComponents(np.uint8(mean > 0))
    totals = np.stack(
        [
            np.bincount(labels.ravel(), weights=f.ravel(), minlength=count)
            for f in fields
        ]
    )
    mass = totals.min(0).clip(0)
    mass[0] = 0
    return mass[labels]


@dataclass
class TurnSurface:
    model: FineSurface
    limits: dict

    @classmethod
    def learn(cls, train, val, seed):
        model = cls(FineSurface.learn(train, val, seed), {})
        peaks = [model.score(im).max() for im in val]
        model.limits = {
            str(q): [float(np.quantile(peaks, q))] for q in (0.9, 0.98, 1.0)
        }
        return model

    def score(self, image):
        inputs = np.dstack((input_planes(image), self.model.reference))
        fields = []
        for i in range(4):
            turned = np.ascontiguousarray(np.rot90(inputs, i))
            fields.append(np.rot90(self.model.net.raw(turned), -i))
        return consistent_regions(fields)

    def masks(self, image):
        score = self.score(image)
        return {
            q: cv.resize(
                np.uint8(score > t), image.shape[1::-1], interpolation=cv.INTER_NEAREST
            )
            > 0
            for q, (t,) in self.limits.items()
        }

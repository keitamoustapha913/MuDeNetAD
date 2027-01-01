"""Find unusual openings and learn the surrounding boundary from intact parts."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch
from torch import nn

from . import shared_overrun as previous
from . import shared_roaming as roaming
from .shared_outsize import Inspector as SizeInspector
from .shared_outsize import outset


@dataclass
class Opening:
    radius: float
    center: tuple[int, int]


def opening(image, region):
    gray = cv.GaussianBlur(cv.cvtColor(image, cv.COLOR_BGR2GRAY), (5, 5), 1)
    best = None
    for level in range(20, 151, 5):
        contours = cv.findContours(
            (gray < level).astype("B"), cv.RETR_LIST, cv.CHAIN_APPROX_SIMPLE
        )[0]
        for c in contours:
            area = -cv.contourArea(c, oriented=True)
            if area < 200 or area > 20000:
                continue
            (x, y), r = cv.minEnclosingCircle(c)
            if area < 0.78 * np.pi * r * r or not region[c[:, 0, 1], c[:, 0, 0]].all():
                continue
            radius = np.sqrt(area / np.pi)
            if best is None or radius > best.radius:
                best = Opening(radius, (round(x), round(y)))
    return best


def directions():
    theta = np.arange(256) * (2 * np.pi / 256)
    return np.c_[np.cos(theta), np.sin(theta)]


def features(image, center, length):
    a = np.arange(length)
    coords = np.array(center) + a[:, None, None] * directions()
    gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
    field = cv.remap(gray, coords.astype("f"), None, cv.INTER_LINEAR).astype("f")
    stack = np.stack(
        [field[(a + j).clip(0, length - 1)] for j in (-5, -3, -1, 0, 1, 3, 5)], 2
    )
    z = (stack - stack.mean(2, keepdims=True)) / (stack.std(2, keepdims=True) + 2)
    return np.concatenate([z, stack / 128 - 1], axis=2), coords


def labels(image, hole, known):
    f, coords = features(image, hole.center, 40)
    mask = cv.remap(known.astype("B"), coords.astype("f"), None, cv.INTER_NEAREST)
    a = np.arange(len(mask))[:, None]
    outer = (a * mask).max(0)
    # Discard rays that miss the part or continue into another object.
    use = (a > hole.radius + 2) & (outer > hole.radius + 3) & (outer < len(mask) - 7)
    return f[use][::8], (abs(a - outer) <= 1)[use][::8]


@torch.random.fork_rng(devices=[])
def train(rows, seed):
    torch.manual_seed(seed)
    x = torch.tensor(np.concatenate([a for a, _ in rows]))
    y = torch.tensor(np.concatenate([b for _, b in rows]), dtype=torch.float32)
    net = nn.Sequential(nn.Linear(14, 24), nn.SiLU(), nn.Linear(24, 1))
    opt = torch.optim.AdamW(net.parameters(), lr=0.01)
    for _ in range(250):
        idx = torch.randint(len(y), (2048,))
        loss = nn.functional.binary_cross_entropy_with_logits(net(x[idx])[:, 0], y[idx])
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval()


def outline(hole, score, shape, adaptive=True):
    a = np.arange(len(score))
    score = np.where(a[:, None] < hole.radius + 3, 0, score)
    peak = score.mean(1).argmax()
    if adaptive:
        # Wrap angles across the seam before smoothing neighboring rays.
        smooth = cv.GaussianBlur(np.tile(score, (1, 3)), (5, 3), 0)[:, 256:512]
        smooth *= np.exp(-0.5 * ((a - peak) / (0.35 * hole.radius)) ** 2)[:, None]
        radii = smooth.argmax(0) + 1
    else:
        radii = np.full(256, peak + 1)
    pts = np.rint(directions() * radii[:, None] + hole.center).astype("i")
    mask = cv.fillPoly(np.zeros(shape, "B"), [pts], 1)
    cv.circle(mask, hole.center, round(hole.radius), 0, -1)
    return mask > 0


@dataclass
class Aperture:
    net: nn.Module
    region: np.ndarray
    limit: float
    samples: int

    @classmethod
    def learn(cls, layer, images, valid, seed):
        if layer is None or layer.outsize is None or not len(images) or not len(valid):
            return None
        region = layer.outsize.region
        ex = layer.base.base.base.extras
        moving = ex.types.moving
        _, centers = roaming.dense(
            moving.net, list(map(roaming.thumb, images)), moving.template
        )
        rows = []
        largest = 0.0
        for i, image in enumerate([*images, *valid]):
            hole = opening(image, region)
            if hole is None:
                continue
            largest = max(largest, hole.radius)
            if i >= len(images):
                continue
            known, xy = outset(image, centers[i, : moving.count], ex)
            if np.linalg.norm(xy - hole.center, axis=1).min() > 4:
                continue
            x, y = labels(image, hole, known)
            if y.any():
                rows.append((x, y))
        if not rows:
            return None
        return cls(train(rows, seed), region, largest + 1, len(rows))

    @torch.no_grad()
    def options(self, image, prior):
        result = dict.fromkeys(("prior", "circle", "gradient", "complete"), prior)
        if prior.any():
            return result
        hole = opening(image, self.region)
        if hole is None or hole.radius <= self.limit or hole.radius + 3 >= 90:
            return result
        f, _ = features(image, hole.center, 90)
        prob = self.net(torch.tensor(f)).sigmoid().numpy()[:, :, 0]
        gradient = np.abs(f[:, :, 9] - f[:, :, 11])
        result["circle"] = outline(hole, prob, prior.shape, False)
        result["gradient"] = outline(hole, gradient, prior.shape)
        result["complete"] = outline(hole, prob, prior.shape)
        return result


@dataclass
class Inspector:
    base: previous.Inspector
    aperture: Aperture | None

    @classmethod
    def learn(cls, sources, images, valid, seed):
        base = previous.Inspector.learn(sources, images, valid, seed)
        layer = base
        while layer is not None and not isinstance(layer, SizeInspector):
            layer = getattr(layer, "base", None)
        return cls(base, Aperture.learn(layer, images, valid, seed))

    def predict(self, image):
        prior = self.base.predict(image)
        return (
            prior
            if self.aperture is None
            else self.aperture.options(image, prior)["complete"]
        )

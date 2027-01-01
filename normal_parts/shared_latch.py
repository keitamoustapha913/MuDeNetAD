"""Learn the spacing and orientation of repeated color patterns in paired components."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch
from torch import nn

from . import shared_unpaired as previous
from .shared_casing import Casing, bodies, cues
from .shared_pairspan import PairSpan


@dataclass
class Patch:
    center: np.ndarray
    axes: np.ndarray
    height: float
    field: np.ndarray

    def inside(self):
        return abs(np.arange(len(self.field)) - 100) <= self.height / 2 - 9

    def features(self):
        return cv.blur(self.field / 255, (3, 15))[:, 15:106:3]


def patches(model, image):
    field = cues(image)
    masks = bodies(model.net, field)
    if len(masks) != 2:
        return
    scale = image.shape[1] / field.shape[1]
    masks.sort(key=lambda m: np.argwhere(m)[:, ::-1].mean(0) @ model.axis)
    for opening in (1, 13):
        for sign, mask in zip((1, -1), masks, strict=True):
            m = cv.morphologyEx(
                mask.astype("B"), cv.MORPH_OPEN, np.ones((opening, opening), "B")
            )
            if not m.any():
                continue
            xy = np.argwhere(m)[:, ::-1].astype("f") * scale + (scale - 1) / 2
            c, _, angle = cv.minAreaRect(xy)
            a = np.deg2rad(angle)
            dirs = np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]])
            u = dirs[np.argmax(abs(dirs @ model.axis))]
            u *= np.sign(u @ model.axis) * sign
            v = np.array([-u[1], u[0]])
            axes = np.stack([u, v])
            width, height = np.ptp(xy @ axes.T, axis=0)
            if not 75 < width < 135 or height <= 20:
                continue
            coords = (
                c
                + np.arange(-100, 101)[:, None, None] * v
                + np.arange(-60, 61)[:, None] * u
            )
            patch = cv.remap(image, coords.astype("f"), None, cv.INTER_LINEAR)
            yield Patch(np.array(c), axes, height, np.ptp(patch, axis=2).astype("f"))


def geometry(bank, level):
    correlations = []
    for patch in bank:
        if patch.height < 95:
            continue
        half = min(100, int(patch.height / 2))
        series = patch.field[107 - half : 94 + half, 65:95].mean(1)
        values = []
        for lag in range(10, 51):
            left = series[:-lag] - series[:-lag].mean()
            right = series[lag:] - series[lag:].mean()
            values.append(
                left @ right / max(1e-6, np.linalg.norm(left) * np.linalg.norm(right))
            )
        correlations.append(values)
    if not correlations:
        return None
    curve = np.median(correlations, 0)
    coverage = (np.stack([p.field[80:121] for p in bank]) > level).mean((0, 1))
    cols = np.flatnonzero(coverage > 0.5)
    if curve.max() < 0.3 or not len(cols):
        return None
    return int(curve.argmax() + 10), int(cols[-1])


@torch.random.fork_rng(devices=[])
def train(bank, seed):
    torch.manual_seed(seed)
    z = torch.tensor(np.vstack([p.features()[p.inside()] for p in bank]))
    net = nn.Sequential(nn.Linear(z.shape[1], 32), nn.SiLU(), nn.Linear(32, 1))
    opt = torch.optim.Adam(net.parameters(), lr=0.004)
    for _ in range(300):
        a = z[torch.randint(len(z), (128,))]
        idx = (torch.arange(a.shape[1]) + torch.randint(-2, 3, (len(a), 1))).clip(
            0, a.shape[1] - 1
        )
        a = a.gather(1, idx)
        batch = torch.cat([a, a.flip(1)])
        score = net(batch)
        loss = nn.functional.binary_cross_entropy_with_logits(
            score[:, 0], (torch.arange(len(batch)) >= len(a)).float()
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval()


@torch.no_grad()
def rank(net, bank):
    best = [(-np.inf, None, None), (-np.inf, None, None)]
    for p in bank:
        left = p.field[:, 28:51].mean(1)
        right = p.field[:, 68:91].mean(1)
        contrast = cv.blur((left - right)[:, None], (1, 19))[:, 0]
        learned = net(torch.tensor(p.features())).numpy().ravel()
        for j, s in enumerate((contrast, learned)):
            s[~p.inside()] = -np.inf
            if s.max() > best[j][0]:
                best[j] = (float(s.max()), p, s)
    return best


def project(patch, center, pitch, edge, level, shape):
    q = np.arange(len(patch.field)) - 100
    field = patch.field
    cols = np.flatnonzero(np.median(field[abs(q - center) < pitch / 4], axis=0) > level)
    start = cols.min(initial=60)
    strength = field[:, start : start + 13].mean(1)
    active = (abs(q - center) <= 0.65 * pitch) & (strength > level)
    if active.any():
        center = q[active].mean()
    half = pitch // 2
    pts = np.array([[start, -half], [edge, -half], [edge, half], [start, half]]) + [
        -60,
        center,
    ]
    xy = pts @ patch.axes + patch.center
    return cv.fillConvexPoly(np.zeros(shape, "B"), np.rint(xy).astype("i"), 1) > 0


@dataclass
class Latch:
    pair: PairSpan
    casing: Casing
    net: nn.Module
    pitch: int
    edge: int
    limits: np.ndarray

    @classmethod
    def learn(cls, extra, images, valid, seed):
        if extra is None or not len(images) or not len(valid):
            return None
        bank = [p for im in images for p in patches(extra.casing, im)]
        geom = geometry(bank, extra.pair.level)
        if geom is None:
            return None
        net = train(bank, seed)
        limits = np.array([0.2 * 255, np.log(99)])
        for im in valid:
            scores = rank(net, patches(extra.casing, im))
            limits = np.maximum(limits, [r[0] for r in scores])
        return cls(extra.pair, extra.casing, net, *geom, limits)

    def options(self, image, prior):
        result = dict.fromkeys(("prior", "contrast", "unguarded", "complete"), prior)
        if prior.all():
            return result
        crowded = len(self.pair.points(image)) >= 3
        for j, (score, patch, signal) in enumerate(
            rank(self.net, patches(self.casing, image))
        ):
            if score <= self.limits[j]:
                continue
            weights = np.maximum(0, signal - (25 if j == 0 else 2))
            center = np.average(np.arange(len(signal)) - 100, weights=weights)
            mask = project(
                patch, center, self.pitch, self.edge, self.pair.level, prior.shape
            )
            if j:
                result["unguarded"] = mask
            if not crowded:
                result["complete" if j else "contrast"] = mask
        return result


@dataclass
class Inspector:
    base: previous.Inspector
    latch: Latch | None

    @classmethod
    def learn(cls, sources, images, valid, seed):
        base = previous.Inspector.learn(sources, images, valid, seed)
        return cls(base, Latch.learn(base.unpaired, images, valid, seed))

    def predict(self, image):
        prior = self.base.predict(image)
        return (
            prior
            if self.latch is None
            else self.latch.options(image, prior)["complete"]
        )

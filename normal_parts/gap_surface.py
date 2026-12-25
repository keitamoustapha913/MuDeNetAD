"""Learn compact and extended damage in exposed spaces between moving parts."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch

from .discontinuity import SurfaceNet
from .materials import saturation


def context(g, d):
    return (
        np.stack(
            [g, d.clip(0, 40) * 6, 128 + 8 * (g - cv.GaussianBlur(g, (0, 0), 2))], 2
        )
        .clip(0, 255)
        .astype("uint8")
    )


def draw(im, rng):
    n = len(im)
    g = im[:, :, 0].astype("f")
    a = np.zeros_like(g)
    center = rng.integers(n // 4, n * 3 // 4, size=2)
    angle = rng.uniform(0, 180)
    compact = rng.random() < 0.5
    if compact:
        radii = tuple(rng.integers(5, 15, size=2).tolist())
        cv.ellipse(a, tuple(center.tolist()), radii, angle, 0, 360, 1, -1)
        diff = cv.GaussianBlur(a, (0, 0), rng.uniform(1, 2)) - a
        z = (
            g
            + diff * rng.uniform(65, 150) * rng.choice([-1, 1])
            + a * rng.uniform(-20, 20)
        )
    else:
        width = rng.uniform(26, 60)
        pos = (
            center
            + np.array([np.cos(np.radians(angle)), np.sin(np.radians(angle))])
            * width
            / 2
        )
        cv.fillConvexPoly(
            a, cv.boxPoints((tuple(pos), (width, 90), angle)).astype("i"), 1
        )
        diff = a - cv.erode(a, np.ones((3, 3), "uint8"))
        z = g + diff * rng.uniform(20, 65) + a * rng.uniform(-15, 10)
    z = cv.GaussianBlur(z - g, (0, 0), rng.uniform(0.5, 1.3)) + g
    d = im[:, :, 1].astype("f") / 6
    return context(np.where(d > 0, z, g), d), a * (d > 0) * (1 if compact else 2)


def crop(g, d, pt):
    return context(*(cv.getRectSubPix(x, (64, 64), pt) for x in (g, d)))


def train(patches, seed, steps=550):
    torch.manual_seed(seed)
    net = SurfaceNet()
    net.head[-1] = torch.nn.Conv2d(16, 3, 1)
    net = net.to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(net.parameters(), lr=0.003)
    rng = np.random.default_rng(seed)
    for step in range(steps):
        if step == int(0.8 * steps):
            opt.param_groups[0]["lr"] = 0.0006
        batch = []
        labels = []
        for i, j in enumerate(rng.integers(len(patches), size=20)):
            im = patches[j]
            x, y = draw(im, rng) if i % 4 else (im, np.zeros(im.shape[:2], "f"))
            batch.append(x)
            labels.append(y[::2, ::2])
        logits = net.logits(torch.from_numpy(np.stack(batch)))
        loss = torch.nn.functional.cross_entropy(
            logits,
            torch.tensor(np.stack(labels), dtype=torch.long),
            weight=torch.tensor([1.0, 4.0, 2.0]),
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval()


@torch.no_grad()
def raw(net, x):
    return net.logits(torch.from_numpy(x[None])).softmax(1)[0].permute(1, 2, 0).numpy()


@dataclass
class GapSurface:
    part: np.ndarray
    level: float
    light: float
    occupied: np.ndarray
    net: SurfaceNet | None = None
    limit: float = 0.0

    def field(self, im):
        g = cv.cvtColor(im, cv.COLOR_BGR2GRAY).astype("f")
        visible = self.part & (saturation(im) < self.level) & (g > self.light)
        distance = cv.distanceTransform(visible.astype("uint8"), cv.DIST_L2, 5)
        detail = abs(cv.GaussianBlur(g, (0, 0), 0.8) - cv.GaussianBlur(g, (0, 0), 2.5))
        response = cv.blur(detail * (distance > 8), (23, 23))
        return response, visible, g, distance

    @classmethod
    def learn(cls, images, part, level, seed):
        sample = images[:: max(1, len(images) // 70)]
        if len(sample) < 8 or not part.any():
            return None
        lightness = np.concatenate(
            [
                cv.cvtColor(im, cv.COLOR_BGR2GRAY)[part & (saturation(im) < level)]
                for im in sample
            ]
        )
        if len(lightness) < 256 or np.ptp(lightness) == 0:
            return None
        light, _ = cv.threshold(lightness, 0, 1, cv.THRESH_OTSU)
        occupied = np.mean([saturation(im) > level for im in sample], 0) >= 0.5
        model = cls(part, level, light, occupied)
        patches = []
        rng = np.random.default_rng(seed)
        for i, im in enumerate(images):
            score, _, g, d = model.field(im)
            model.limit = max(model.limit, float(score.max()))
            if i % 3:
                continue
            g, d = [cv.resize(x, None, fx=0.5, fy=0.5) for x in (g, d)]
            pts = np.argwhere(d > 10)
            if len(pts):
                for j in rng.integers(len(pts), size=4):
                    patches.append(crop(g, d, tuple(pts[j, ::-1].tolist())))
        if len(patches) < 32 or model.limit <= 0:
            return None
        with torch.random.fork_rng(devices=[]):
            model.net = train(patches, seed)
        return model

    def calibrate(self, validation):
        for im in validation:
            self.limit = max(self.limit, float(self.field(im)[0].max()))

    def predict(self, im, *, fallback=True):
        z, visible, g, d = self.field(im)
        if z.max() <= 1.1 * self.limit:
            return None
        x = context(*(cv.resize(y, None, fx=0.5, fy=0.5) for y in (g, d)))
        probs = cv.resize(raw(self.net, x), g.shape[::-1])
        mask = self.segment(z, visible, probs)
        if mask is not None or not fallback:
            return mask
        # An unfamiliar contour can leave the semantic mask empty. Preserve
        # only local support connected to the independently calibrated peaks.
        _, labels = cv.connectedComponents(np.uint8(visible & (z > 0.75 * self.limit)))
        ids = np.unique(labels[z > 1.1 * self.limit])
        if not (ids > 0).any():
            return None
        return np.isin(labels, ids[ids > 0]).astype("f")

    def segment(self, score, visible, probs):
        # Contained damage has a local boundary. A transparent layer may
        # only be visible along a short stretch of a much larger region.
        peaks = score > self.limit
        if not peaks.any():
            return None
        if probs[peaks, 1].mean() > 0.5:
            _, labels = cv.connectedComponents(
                np.uint8(visible & (probs[:, :, 1] > 0.35))
            )
            ids = np.unique(labels[peaks])
            mask = np.isin(labels, ids[ids > 0])
        else:
            opened = cv.morphologyEx(
                np.uint8(visible), cv.MORPH_OPEN, np.ones((9, 9), "uint8")
            )
            _, labels = cv.connectedComponents(opened)
            mask = np.zeros_like(visible)
            for i in np.unique(labels[score > self.limit * 0.55]):
                if not i:
                    continue
                region = (labels == i) & self.occupied
                if region.any() and (probs[region, 2] > 0.5).mean() > 0.1:
                    mask |= region
        return mask.astype("f") if mask.any() else None

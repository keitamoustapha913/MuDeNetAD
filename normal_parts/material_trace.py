"""Learn unusual directional contrast within a discovered material."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


@dataclass
class Scan:
    window: tuple
    mask: np.ndarray
    length: int
    offset: int

    @classmethod
    def from_region(cls, region, shape):
        full = cv.resize(np.uint8(region), shape[::-1], interpolation=cv.INTER_NEAREST)
        inside = cv.distanceTransform(full, cv.DIST_L2, 5) > max(shape) / 64
        length = 2 * round(np.sqrt(inside.sum()) / 10) + 1
        if length < 11:
            return None
        x, y, w, h = cv.boundingRect(np.uint8(inside))
        return cls(
            (x, y, w, h),
            inside[y : y + h, x : x + w].astype("f"),
            length,
            round(length / 10),
        )

    def candidates(self, gray):
        x, y, w, h = self.window
        patch = gray[y : y + h, x : x + w].astype("f")
        size = round(np.hypot(w, h))
        result = []

        def smooth(a):
            return cv.blur(a, (self.length, 1))

        for angle in range(0, 180, 5):
            mat = cv.getRotationMatrix2D((w / 2, h / 2), angle, 1)
            mat[:, 2] += [(size - w) / 2, (size - h) / 2]
            field = cv.warpAffine(patch, mat, (size, size))
            keep = cv.warpAffine(self.mask, mat, (size, size))
            mean = smooth(field)
            spread = np.sqrt(np.maximum(0, smooth(field**2) - mean**2))
            valid = smooth(keep) > 0.999
            valid[: self.offset] = False
            valid[-self.offset :] = False
            valid[:, : self.length // 2] = False
            valid[:, -(self.length // 2) :] = False
            if not valid.any():
                continue
            left, right = (
                np.roll(mean, k, axis=0) for k in (self.offset, -self.offset)
            )
            contrast = np.minimum(left, right) - mean
            # Propose one even, dark segment per orientation.
            score = contrast / (spread + 1)
            _, peak, _, (u, v) = cv.minMaxLoc(score, mask=np.uint8(valid))
            center = cv.invertAffineTransform(mat) @ [u, v, 1] + [x, y]
            result.append(
                [
                    *center,
                    angle,
                    peak,
                    contrast[v, u],
                    spread[v, u],
                    mean[v, u],
                    spread[v - self.offset, u],
                    spread[v + self.offset, u],
                ]
            )
        return np.asarray(result, dtype="f").reshape(-1, 9)

    def trace(self, gray, row):
        x, y, angle = row[:3]
        length, offset = self.length, self.offset
        u, v = np.meshgrid(
            np.arange(-length, length + 1), np.arange(-offset, offset + 1)
        )
        c, s = np.cos(np.deg2rad(angle)), np.sin(np.deg2rad(angle))
        grid = np.stack([x + u * c - v * s, y + u * s + v * c], 2).astype("f")
        a = cv.remap(
            gray.astype("f"), grid, None, cv.INTER_LINEAR, borderMode=cv.BORDER_REFLECT
        )
        mu = a[:, length - length // 2 : length + length // 2 + 1].mean(1)
        limit = (mu.min() + min(mu[0], mu[-1])) / 2
        rows = np.where(mu < limit)[0]
        if not len(rows):
            return np.zeros_like(gray, bool)
        line = cv.blur(a[rows].mean(0)[None], (offset, 1))[0]
        indices = np.where(line >= limit)[0]
        lo = max(indices[indices < length], default=-1) + 1
        hi = min(indices[indices > length], default=2 * length + 1) - 1
        gy, gx = np.ogrid[: gray.shape[0], : gray.shape[1]]
        ux = (gx - x) * c + (gy - y) * s + length
        vx = -(gx - x) * s + (gy - y) * c + offset
        return (
            (ux >= lo - 0.5)
            & (ux <= hi + 0.5)
            & (vx >= rows[0] - 0.5)
            & (vx <= rows[-1] + 0.5)
        )


def features(rows):
    return torch.from_numpy(np.log(np.maximum(1, rows[:, 4:])))


def fit(values, seed, steps):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        net = nn.Sequential(
            nn.Linear(values.size(1), 32),
            nn.SiLU(),
            nn.Linear(32, 16),
            nn.SiLU(),
            nn.Linear(16, 1),
        )
        opt = torch.optim.AdamW(net.parameters(), lr=0.004)
        for _ in range(steps):
            a = values[torch.randint(len(values), (256,))]
            b = a.clone()
            # Simulate stronger contrast and a smoother center simultaneously.
            b[:, 0] += torch.rand(len(a)) * 2
            b[:, 1] -= torch.rand(len(a)) * 2
            score = net(torch.cat([a, b])).view(2, -1)
            loss = F.softplus(score[0]).mean() + F.softplus(-score[1]).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
    return net.eval()


@dataclass
class MaterialTrace:
    scan: Scan
    net: nn.Module
    mean: torch.Tensor
    scale: torch.Tensor
    limit: float

    @classmethod
    def learn(cls, train, validation, region, seed, *, steps=500):
        if not len(train) or not len(validation):
            return None
        scan = Scan.from_region(region, train[0].shape[:2])
        if scan is None:
            return None

        def collect(images):
            return np.concatenate(
                [scan.candidates(cv.cvtColor(im, cv.COLOR_BGR2GRAY)) for im in images]
            )

        return cls.from_rows(scan, collect(train), collect(validation), seed, steps)

    @classmethod
    def from_rows(cls, scan, rows, calibration, seed, steps=500):
        if len(rows) < 2:
            return None
        values = features(rows)
        mean = values.mean(0)
        scale = values.std(0).clamp_min(0.01)
        net = fit((values - mean) / scale, seed, steps)
        model = cls(scan, net, mean, scale, 0.0)
        if not len(calibration):
            return None
        model.limit = float(model.scores(np.vstack([rows, calibration])).max())
        return model

    @torch.no_grad()
    def scores(self, rows):
        return self.net((features(rows) - self.mean) / self.scale).flatten().numpy()

    def predict(self, image):
        gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
        rows = self.scan.candidates(gray)
        if len(rows):
            scores = self.scores(rows)
            if scores.max() > self.limit:
                mask = self.scan.trace(gray, rows[scores.argmax()])
                if mask.any():
                    return mask
        return None

    def report(self):
        return {
            "length": self.scan.length,
            "offset": self.scan.offset,
            "limit": self.limit,
        }

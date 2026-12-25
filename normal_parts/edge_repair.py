"""Find new edges on normally quiet surfaces and segment their local support."""

import cv2 as cv
import numpy as np
import torch
from torch import nn


def gray(image):
    return cv.cvtColor(image, cv.COLOR_BGR2GRAY).astype("f")


def curvature(g):
    smooth = cv.GaussianBlur(g, (0, 0), 0.65)
    return cv.Laplacian(smooth, cv.CV_32F)[::2, ::2]


def energy(g):
    smooth = cv.GaussianBlur(g, (0, 0), 0.65)
    dx = cv.Sobel(smooth, cv.CV_32F, 1, 0)[::2, ::2]
    dy = cv.Sobel(smooth, cv.CV_32F, 0, 1)[::2, ::2]
    # Discount steep gradients already explained by a broad material edge.
    slope = cv.blur(cv.magnitude(dx, dy), (5, 5))
    return cv.blur(abs(curvature(g)), (5, 5)) / (1 + 0.02 * slope)


def simulate(g, rng):
    """Add a bent bright or dark line to a copy of a normal training crop."""
    mask = np.zeros_like(g)
    p = rng.integers(10, 38, 2)
    a = rng.uniform(0, np.pi)
    v = np.array([np.sin(a), np.cos(a)]) * rng.uniform(4, 17)
    path = np.int32([p - v, p + rng.normal(0, 1.8, 2), p + v])
    cv.polylines(mask, [path], False, 1, int(rng.integers(1, 5)))
    mask = cv.GaussianBlur(mask, (5, 5), rng.uniform(0.4, 1.2))
    changed = g + mask * rng.choice([-1, 1]) * rng.uniform(25, 145)
    return np.clip(changed, 0, 255).astype("f"), mask


def features(g, mean, scale):
    c = curvature(g)
    return np.stack([(energy(g) - mean) / scale, abs(c) / scale, c / scale]).clip(
        -25, 25
    )


class EdgeRepair(nn.Module):
    def __init__(self, mean, scale):
        super().__init__()
        self.mean = mean
        self.scale = scale
        self.net = nn.Sequential(
            nn.Conv2d(3, 12, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(12, 12, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(12, 1, 3, padding=1),
        )

    @classmethod
    def learn(cls, images, validation, seed, steps=500):
        normal = [gray(im) for im in images[::5]]
        if not normal or min(normal[0].shape) < 50 or not len(validation):
            return None
        values = np.stack([energy(g) for g in normal])
        mean, sd = values.mean(0), values.std(0)
        if not sd.any():
            return None
        scale = sd + 0.2 * sd.mean()
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            model = cls(mean, scale)
            model.fit(normal, np.random.default_rng(seed), steps)
        model.limit = max(model.score(gray(im)).max() for im in validation)
        return model.eval()

    def fit(self, normal, rng, steps):
        opt = torch.optim.AdamW(self.parameters(), lr=0.004)
        h, w = self.mean.shape
        for _ in range(steps):
            batch, targets = [], []
            for i in range(16):
                k, y, x = rng.integers([len(normal), h - 24, w - 24])
                g = normal[k][2 * y : 2 * y + 48, 2 * x : 2 * x + 48].copy()
                mask = np.zeros_like(g)
                if i % 4:
                    g, mask = simulate(g, rng)
                part = np.s_[y : y + 24, x : x + 24]
                batch.append(features(g, self.mean[part], self.scale[part]))
                targets.append(cv.resize(mask, (24, 24), interpolation=cv.INTER_AREA))
            # Ignore derivative artifacts introduced at crop boundaries.
            logits = self.net(torch.from_numpy(np.stack(batch)))[:, 0, 4:-4, 4:-4]
            target = torch.from_numpy(np.stack(targets))[:, 4:-4, 4:-4]
            loss = nn.functional.binary_cross_entropy_with_logits(
                logits, target, pos_weight=torch.tensor(5.0)
            )
            opt.zero_grad()
            loss.backward()
            opt.step()

    def score(self, g):
        z = (energy(g) - self.mean) / self.scale
        z[:8] = z[-8:] = z[:, :8] = z[:, -8:] = -np.inf
        return z

    @torch.no_grad()
    def predict(self, image):
        g = gray(image)
        peaks = self.score(g) > self.limit
        if not peaks.any():
            return None
        near = cv.dilate(np.uint8(peaks), np.ones((13, 13), "uint8"))
        inputs = features(g, self.mean, self.scale)
        logits = self.net(torch.from_numpy(inputs[None]))[0, 0].numpy()
        support = cv.dilate(logits, np.ones((3, 3), "uint8")) > -1
        mask = support & (near > 0)
        if not mask.any():
            return None
        return cv.resize(
            np.float32(mask), g.shape[::-1], interpolation=cv.INTER_NEAREST
        )

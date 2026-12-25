"""Recognize translucent surface bands using pairs of parallel color transitions."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch
from torch import nn


def candidates(image, rows):
    """Scan component interiors for two edges facing into a less saturated band."""
    color = image[..., 0].astype("f") - image[..., 2].astype("f")
    dy, dx = np.ogrid[-66:67, -36:37]
    kernel = np.ones((38, 1), "B")
    result = []
    for x, y, r in rows:
        if r < 40:
            continue
        crop = cv.getRectSubPix(color, (144, 144), (float(x), float(y)))
        crop = cv.GaussianBlur(crop, (3, 3), 0.65)
        valid = (np.abs(dx) + 26) ** 2 + dy**2 < (r * 0.84) ** 2
        for angle in range(0, 180, 2):
            mat = cv.getRotationMatrix2D((72, 72), angle, 1)
            mat[:, 2] -= [9, 1]
            z = cv.warpAffine(crop, mat, (127, 143), borderMode=cv.BORDER_REFLECT)
            d = z[2:] - z[:-2]
            step = d[4:-4] - (d[:-8] + d[8:]) / 2
            g = cv.blur(step / (np.abs(step) + 5), (53, 1))[:, 27:-27] * valid
            # At each end find the strongest start 20 to 57 pixels earlier.
            starts = cv.dilate(g, kernel, anchor=(0, 37))
            _, peak, _, (u, v) = cv.minMaxLoc(np.minimum(-g[20:], starts[:-20]))
            if peak <= 0:
                continue
            lo = max(v - 37, 0)
            i = lo + g[lo : v + 1, u].argmax()
            result.append([peak, angle, u - 36, i - 66, v + 20 - 66, x, y, r])
    return np.array(sorted(result, reverse=True)[:12], dtype="f").reshape(-1, 8)


def patches(image, poses):
    """Read both edges from outside to inside in the same orientation."""
    _, ang, u, i, j, x, y, _ = poses.astype(float).T[:, :, None, None, None]
    u = u + np.arange(-26, 27)[None, None, None, :]
    v = np.arange(-6, 7)[None, None, :, None]
    v = np.concatenate([i + v, j - v], axis=1)
    c = np.cos(np.deg2rad(ang))
    s = np.sin(np.deg2rad(ang))
    grid = np.stack([x - 0.5 + c * u - s * v, y - 0.5 + s * u + c * v], -1).astype("f")
    a = cv.remap(
        image,
        grid.reshape(-1, 53, 2),
        None,
        cv.INTER_LINEAR,
        borderMode=cv.BORDER_REFLECT,
    )
    return a.reshape(len(poses), 2, 13, 53, 3).astype("f")


def features(z):
    d = z[:, :, 7:10] - z[:, :, 3:6]
    outer = z[:, :, 0:3].mean((2, 3))
    inner = z[:, :, 10:].mean((2, 3))
    grad = z[:, :, 7] - z[:, :, 5]
    return np.concatenate(
        [
            d.mean((2, 3)),
            d.std((2, 3)),
            inner - outer,
            outer,
            grad.mean(2),
            grad.std(2),
        ],
        2,
    ).reshape(len(z), 36)


def simulate(z, rng):
    """Add a shared translucent layer with independently perturbed edges."""
    n = len(z)
    alpha = rng.uniform(0.06, 0.32, (n, 1, 1, 1, 1))
    color = rng.uniform(150, 255, (n, 1, 1, 1, 1))
    v = np.arange(-6, 7)[None, None, :, None, None]
    d = rng.uniform(-1, 1, (n, 2, 1, 1, 1)) + np.linspace(-1, 1, 53)[
        None, None, None, :, None
    ] * rng.uniform(-1.5, 1.5, (n, 2, 1, 1, 1))
    w = alpha / (1 + np.exp((d - v) / rng.uniform(0.4, 1.5, (n, 1, 1, 1, 1))))
    return (z + (color - z) * w).astype("f")


def project(shape, pose):
    _, angle, _, lo, hi, x, y, r = pose
    v, u = np.ogrid[: shape[0], : shape[1]]
    a = u - x + 0.5
    b = v - y + 0.5
    across = b * np.cos(np.deg2rad(angle)) - a * np.sin(np.deg2rad(angle))
    return (across >= lo) & (across <= hi) & (a * a + b * b <= r * r)


@dataclass
class Film:
    inventory: object
    net: nn.Module
    mean: torch.Tensor
    scale: torch.Tensor
    limits: np.ndarray
    foreground: object | None = None

    @classmethod
    def learn(cls, inventory, train, validation, seed):
        rng = np.random.default_rng(seed)

        def collect(images, augment):
            for image in images:
                found = inventory.components(image)
                if found is None:
                    continue
                poses = candidates(image, found[0])
                if len(poses):
                    z = patches(image, poses)
                    yield (
                        poses[:, 0],
                        features(z),
                        features(simulate(z, rng)) if augment else None,
                    )

        fit = list(collect(train, True))
        held = list(collect(validation, False))
        if not fit or not held:
            return None
        normal = np.vstack([f for _, f, _ in fit])
        fake = np.vstack([b for _, _, b in fit])
        model = cls.fit(inventory, normal, fake, seed)
        all_rows = fit + held
        model.limits = np.array(
            [
                max(p.max() for p, _, _ in all_rows),
                model.score(np.vstack([f for _, f, _ in all_rows])).max(),
            ]
        )
        return model

    @classmethod
    def fit(cls, inventory, normal, fake, seed, steps=600):
        x = torch.tensor(np.vstack([normal, fake]), dtype=torch.float32)
        mu = x.mean(0)
        sd = x.std(0).clamp_min(0.1)
        x = (x - mu) / sd
        y = torch.arange(len(x)) >= len(normal)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            net = nn.Sequential(
                nn.Linear(x.size(1), 48),
                nn.SiLU(),
                nn.Linear(48, 24),
                nn.SiLU(),
                nn.Linear(24, 1),
            )
            opt = torch.optim.AdamW(net.parameters(), lr=0.004)
            for _ in range(steps):
                i = torch.randint(len(x), (256,))
                loss = nn.functional.binary_cross_entropy_with_logits(
                    net(x[i])[:, 0], y[i].float()
                )
                opt.zero_grad()
                loss.backward()
                opt.step()
        return cls(inventory, net.eval(), mu, sd, np.full(2, np.inf))

    @torch.no_grad()
    def score(self, values):
        return self.net((torch.from_numpy(values) - self.mean) / self.scale).numpy()[
            :, 0
        ]

    def proposals(self, image):
        if self.foreground is not None:
            rows = self.foreground.locate(image)
            if rows is not None:
                yield from self.at_positions(image, rows)
            return
        found = self.inventory.components(image)
        if found is None:
            return
        yield from self.at_positions(image, found[0])

    def at_positions(self, image, rows):
        poses = candidates(image, rows)
        if not len(poses):
            return
        scores = self.score(features(patches(image, poses)))
        edge = poses[:, 0] > self.limits[0]
        learned = scores > self.limits[1]
        for name, keep in (
            ("edges", edge),
            ("neural", learned),
            ("joint", edge & learned),
        ):
            if keep.any():
                idx = 0 if name == "edges" else np.where(keep, scores, -np.inf).argmax()
                yield name, project(image.shape[:2], poses[idx])

    def predict(self, image):
        return next((m for name, m in self.proposals(image) if name == "joint"), None)

    def report(self):
        return self.limits.tolist()

"""Transfer a pixel scoring rule across collections using normal ranges as inputs."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch
from torch import nn


def channels(image):
    """Measure brightness, chroma and detail at two spatial scales."""
    x = image.astype(np.float32)
    y = cv.cvtColor(x, cv.COLOR_BGR2GRAY)
    fields = []
    for k in (3, 11):
        smooth = cv.blur(x, (k, k))
        b, g, r = cv.split(smooth)
        fields.extend(
            [
                cv.blur(y, (k, k)),
                r - g,
                b - g,
                cv.blur(abs(y - cv.blur(y, (k, k))), (k, k)),
            ]
        )
    return np.stack(fields, axis=-1)


@dataclass
class Envelope:
    low: np.ndarray
    high: np.ndarray
    scale: np.ndarray

    @classmethod
    def learn(cls, images):
        n = 0
        for image in images:
            x = channels(image)
            n += 1
            if n == 1:
                low, high, mean, m2 = x.copy(), x.copy(), x.copy(), np.zeros_like(x)
            else:
                np.minimum(low, x, out=low)
                np.maximum(high, x, out=high)
                delta = x - mean
                mean += delta / n
                m2 += delta * (x - mean)
        if n < 2:
            raise ValueError("Need at least two reference images")
        return cls(low, high, np.sqrt(m2 / n) + 2)

    def inputs(self, image):
        x = channels(image)
        excess = np.maximum(np.maximum(x - self.high, self.low - x), 0) / self.scale
        strength = excess.max(-1)
        return np.concatenate(
            [
                np.log1p(excess),
                np.log1p(self.scale),
                *[np.log1p(cv.blur(strength, (k, k)))[..., None] for k in (3, 9, 21)],
            ],
            axis=-1,
        )


def altered(image, rng):
    mask = np.zeros(image.shape[:2], np.uint8)
    h, w = mask.shape
    center = (int(rng.integers(w)), int(rng.integers(h)))
    axes = (int(rng.integers(4, 28)), int(rng.integers(1, 10)))
    cv.ellipse(mask, center, axes, float(rng.uniform(0, 180)), 0, 360, 255, -1)
    color = rng.uniform(0, 255, 3)
    alpha = cv.GaussianBlur(mask, (5, 5), 0)[..., None] * (rng.uniform(0.3, 1) / 255)
    return (image * (1 - alpha) + color * alpha).astype(np.uint8), mask > 0


def examples(reference, images, seed, *, paired=False):
    rng = np.random.default_rng(seed)
    rows = []
    for image in images:
        normal = reference.inputs(image).reshape(-1, 19)
        hard = np.argpartition(normal[:, -3], -128)[-128:]
        edited, mask = altered(image, rng)
        positives = reference.inputs(edited)[mask]
        ordinary = normal[rng.integers(len(normal), size=128)]
        selected = rng.integers(len(positives), size=256)
        if paired:
            # Match negative locations to prevent the local scale from revealing the class.
            healthy = normal[mask.ravel()][selected]
        else:
            healthy = np.vstack([normal[hard], ordinary])
        rows.append(np.vstack([healthy, positives[selected]]))
    return torch.from_numpy(np.stack(rows))


def transfer(sources, target, seed):
    """Exclude the entire target collection from gradient updates."""
    train = torch.cat([rows for key, rows in sources.items() if key != target])
    y = torch.arange(train.size(1)) >= train.size(1) // 2
    labels = y.expand(train.size(0), -1).reshape(-1).float()
    x = train.flatten(0, 1)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        net = nn.Sequential(
            nn.Linear(x.size(-1), 32),
            nn.SiLU(),
            nn.Linear(32, 16),
            nn.SiLU(),
            nn.Linear(16, 1),
        )
        optimizer = torch.optim.AdamW(net.parameters(), lr=0.004)
        for _ in range(400):
            idx = torch.randint(len(x), (512,))
            loss = nn.functional.binary_cross_entropy_with_logits(
                net(x[idx]).flatten(), labels[idx]
            )
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    return net.eval()


@torch.no_grad()
def scores(x, net):
    direct = x[:, :, -3].copy()
    learned = net(torch.from_numpy(x)).squeeze(-1).numpy()
    return direct, cv.blur(learned, (3, 3))

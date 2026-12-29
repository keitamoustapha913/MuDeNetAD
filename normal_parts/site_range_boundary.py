"""Refine a stable-range alarm using synthetic marks on healthy photos."""

import cv2 as cv
import numpy as np
import torch
from torch import nn


def marked(image, rng):
    h, w = image.shape[:2]
    marks = np.zeros((h, w), np.uint8)
    for _ in range(80):
        x, y = rng.integers([0, 0], [w, h])
        dx, dy = rng.integers(-20, 21, 2)
        cv.line(
            marks,
            (x, y),
            (x + dx, y + dy),
            int(rng.integers(1, 255)),
            int(rng.integers(1, 8)),
        )
    alpha = cv.GaussianBlur((marks > 0).astype(np.float32), (5, 5), 0.9) * rng.uniform(
        0.4, 1
    )
    color = cv.dilate(marks, np.ones((3, 3), np.uint8))
    changed = image * (1 - alpha[:, :, None]) + color[:, :, None] * alpha[:, :, None]
    return changed.astype(np.uint8), marks > 0


def measurements(base, image):
    z = base.deviation(image)
    width = (base.high - base.low) / 255
    return np.dstack((np.log1p(10 * z), np.log1p(10 * cv.blur(z, (13, 13))), width))


def examples(base, images, seed):
    rng = np.random.default_rng(seed)
    data = []
    for image in images:
        normal = measurements(base, image)
        changed, marks = marked(image, rng)
        synthetic = measurements(base, changed)
        # Include healthy locations where the reference range was exceeded.
        groups = [
            normal[normal.max(2) > 0],
            normal[normal[:, :, :3].max(2) > 0],
            synthetic[marks],
        ]
        for i in (0, 1):
            if not len(groups[i]):
                groups[i] = normal.reshape(-1, 9)
        data.append(np.stack([g[rng.integers(len(g), size=256)] for g in groups]))
    return np.concatenate(data, axis=1)


def fit(base, images, seed):
    return fit_samples(examples(base, images, seed), seed)


def fit_samples(data, seed):
    """Train on two healthy sample groups and one synthetic group."""
    x = torch.from_numpy(data.reshape(-1, 9))
    n = data.shape[1]
    y = torch.cat([torch.zeros(2 * n), torch.ones(n)])
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        net = nn.Sequential(
            nn.Linear(9, 24), nn.ReLU(), nn.Linear(24, 12), nn.ReLU(), nn.Linear(12, 1)
        )
        optimizer = torch.optim.Adam(net.parameters(), lr=0.01)
        for _ in range(500):
            indices = torch.randint(len(x), (512,))
            loss = nn.functional.binary_cross_entropy_with_logits(
                net(x[indices]).flatten(), y[indices]
            )
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    return net.eval()


@torch.no_grad()
def boundary(net, base, image):
    x = measurements(base, image)
    valid = x[:, :, :3].max(2) > 0
    logits = np.full(valid.shape, -10, np.float32)
    logits[valid] = net(torch.from_numpy(x[valid])).flatten().numpy().clip(-10)
    return cv.blur(logits, (5, 5)) > 3

"""Learn a pixel decision from synthetic objects and a rough, incomplete proposal."""

import cv2 as cv
import numpy as np
import torch
from torch import nn

from .filament import filament


def block(crop, rng):
    n = len(crop)
    alpha = np.zeros((n, n), "f")
    center = tuple(map(int, rng.integers(n // 3, 2 * n // 3, 2)))
    axes = (int(rng.integers(10, 28)), int(rng.integers(5, 16)))
    cv.ellipse(alpha, center, axes, rng.uniform(0, 180), 0, 360, 1, -1)
    delta = rng.uniform(15, 240) + rng.normal(0, 25, 3)
    y, x = np.indices(alpha.shape, dtype="f")
    shade = rng.uniform(-1, 1) * (x - center[0]) + rng.uniform(-1, 1) * (y - center[1])
    material = (delta + shade[..., None]).clip(0, 255)
    change = cv.GaussianBlur(
        ((material - crop) * alpha[..., None]).astype("f"),
        (7, 7),
        rng.uniform(0.4, 1.5),
    )
    return np.uint8((crop + change).clip(0, 255)), alpha


def simulate(crop, rng, thin):
    image, alpha = (filament if thin else block)(crop, rng)
    truth = alpha > 0.5
    y, x = np.where(truth)
    if not len(y):
        return None
    j = rng.integers(len(y))
    mask = np.zeros(truth.shape, "B")
    center = (int(x[j] + rng.integers(-6, 7)), int(y[j] + rng.integers(-6, 7)))
    axes = (int(rng.integers(12, 33)), int(rng.integers(12, 33)))
    cv.ellipse(mask, center, axes, rng.uniform(0, 180), 0, 360, 1, -1)
    return image, mask.astype(bool), truth


def features(image, mask):
    ring = cv.dilate(np.uint8(mask), np.ones((31, 31), "B")).astype(bool) & ~mask
    if ring.sum() < 4 or not mask.any():
        return None
    pixels = image[ring].astype("f")
    z = image.astype("f") - pixels.mean(0)
    inv = np.linalg.inv(np.cov(pixels.T) + np.eye(3) * 9).astype("f")
    distance = np.sqrt(np.maximum(0, ((z @ inv) * z).sum(2)))
    # Estimate the color of the most unusual material inside the proposal.
    peak = np.percentile(distance[mask], 95)
    anchor = np.median(z[mask & (distance >= peak)], axis=0)
    gap = z - anchor
    relative = np.sqrt(np.maximum(0, ((gap @ inv) * gap).sum(2)))
    diff = np.linalg.norm(gap, axis=2)
    gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY).astype("f")
    result = [
        np.log1p(distance),
        np.log1p(relative),
        diff / 128,
        gray / 128,
        (image.max(2) - image.min(2)) / 128,
        mask.astype("f"),
    ]
    for w in (3, 7, 15):
        mu = cv.blur(gray, (w, w))
        std = np.sqrt(np.maximum(0, cv.blur(gray**2, (w, w)) - mu**2))
        result.extend(
            [
                cv.blur(result[0], (w, w)),
                cv.blur(result[1], (w, w)),
                cv.blur(result[2], (w, w)),
                (gray - mu) / 64,
                std / 32,
            ]
        )
    return np.dstack(result).astype("f")


def samples(crops, seed):
    rng = np.random.default_rng(seed)
    result = []
    for j, crop in enumerate(crops):
        simulated = simulate(crop, rng, j % 2 == 0)
        if simulated is None:
            continue
        image, mask, truth = simulated
        x = features(image, mask)
        if x is None:
            continue
        pos = rng.choice(np.flatnonzero(truth), size=64)
        neg = rng.choice(np.flatnonzero(~truth), size=256)
        idx = np.concatenate([pos, neg])
        result.append(
            np.column_stack([x.reshape(-1, x.shape[2])[idx], truth.ravel()[idx]])
        )
    return np.concatenate(result)


def fit(rows, seed, steps=1000):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        data = torch.from_numpy(rows)
        net = nn.Sequential(
            nn.Linear(data.size(1) - 1, 48),
            nn.SiLU(),
            nn.Linear(48, 32),
            nn.SiLU(),
            nn.Linear(32, 1),
        )
        opt = torch.optim.AdamW(net.parameters(), lr=0.004)
        for _ in range(steps):
            batch = data[torch.randint(len(data), (512,))]
            z = net(batch[:, :-1])[:, 0]
            loss = nn.functional.binary_cross_entropy_with_logits(z, batch[:, -1])
            opt.zero_grad()
            loss.backward()
            opt.step()
        return net.eval()


@torch.no_grad()
def response(net, x):
    return net(torch.from_numpy(x))[:, :, 0].numpy()


def component(logits, mask, threshold=0):
    _, labels = cv.connectedComponents(np.uint8(logits > threshold))
    votes = np.bincount(labels[mask], minlength=1)
    votes[0] = 0
    return labels == votes.argmax() if votes.any() else np.zeros_like(mask)


def window(mask):
    x, y, w, h = cv.boundingRect(mask.astype("B"))
    return np.s_[max(0, y - 48) : y + h + 48, max(0, x - 48) : x + w + 48]


def predict(net, image, mask, threshold=0, *, bridge=False):
    sl = window(mask)
    x = features(image[sl], mask[sl])
    result = np.zeros_like(mask)
    if x is not None:
        field = response(net, x) - threshold
        result[sl] = (reconnect if bridge else component)(field, mask[sl])
    return result


def reconnect(logits, mask):
    """Allow weak pixels within two steps of a strong response to join fragments."""
    strong = logits > 0
    support = cv.dilate(strong.astype("B"), np.ones((5, 5), "B")).astype(bool)
    return component(support & (logits > -2), mask & strong)

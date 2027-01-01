"""Learn membership from color profiles oriented across a proposed edge."""

import cv2 as cv
import numpy as np
import torch

from boundary_affinity import band, simulate, train
from boundary_window import natural
from normal_parts.data import read


def features(image, mask, y, x):
    m = mask.astype("f")
    blurred = cv.GaussianBlur(m, (13, 13), 2)
    dx, dy = [cv.Sobel(blurred, -1, i, 1 - i)[y, x, None] for i in (1, 0)]
    norm = np.hypot(dx, dy).clip(1e-5)
    offsets = np.arange(-8, 9, dtype="f")
    u = np.ascontiguousarray(x[:, None] + dx / norm * offsets, dtype="f")
    v = np.ascontiguousarray(y[:, None] + dy / norm * offsets, dtype="f")

    def sample(a):
        return cv.remap(a, u, v, cv.INTER_LINEAR, borderMode=cv.BORDER_REPLICATE)

    parts = [sample(m) - 0.5]
    for a in (image, cv.blur(image, (5, 5))):
        c = sample(a).astype("f")
        parts.append(((c - c.mean(1, keepdims=True)) / 64).reshape(len(x), -1))
    return np.concatenate(parts, axis=1)


def learn(roots, seed, mixed):
    rng = np.random.default_rng(seed)
    jitter = np.random.default_rng(seed + 100)
    rows = []
    for root in roots:
        paths = sorted((root / "train/good").glob("*.png"))
        for i in rng.permutation(len(paths))[:48]:
            image = read(paths[i])
            for j in range(10):
                y, x = [rng.integers(s - 63) for s in image.shape[:2]]
                patch = image[y : y + 64, x : x + 64]
                im, m, t = (natural if mixed and j % 2 else simulate)(patch, jitter)
                yy, xx = np.where(band(m))
                if not len(yy):
                    continue
                ids = rng.integers(len(yy), size=96)
                yy, xx = yy[ids], xx[ids]
                rows.append((features(im, m, yy, xx), t[yy, xx]))
    return train(tuple(map(np.concatenate, zip(*rows, strict=True))), seed)


@torch.no_grad()
def proposals(nets, image, mask):
    if not mask.any() or mask.all():
        return {}
    y, x = np.where(band(mask))
    scores = []
    for start in range(0, len(y), 30000):
        sl = slice(start, start + 30000)
        z = torch.from_numpy(features(image, mask, y[sl], x[sl]))
        scores.append(np.stack([net(z)[:, 0].sigmoid().numpy() for net in nets]))
    a, b = np.concatenate(scores, axis=1)
    result = {}
    for name, p in (("paint", a), ("mixed", b), ("agree", np.minimum(a, b))):
        q = np.maximum(a, b) if name == "agree" else p
        for limit in (0.95, 0.99):
            for mode in ("add", "both"):
                edited = mask.copy()
                values = mask[y, x] | (p > limit)
                if mode == "both":
                    values &= q >= 1 - limit
                edited[y, x] = values
                result[f"{name}_{limit}_{mode}"] = edited if edited.any() else mask
    return result


def bounded(original, proposed):
    # Reject the entire edit if the number of new pixels exceeds 10%.
    return 10 * (proposed - original) <= original


@torch.no_grad()
def expand(net, image, prior):
    if not prior.any() or prior.all():
        return prior
    y, x = np.where(band(prior) & ~prior)
    edited = prior.copy()
    for start in range(0, len(y), 30000):
        sl = slice(start, start + 30000)
        z = torch.from_numpy(features(image, prior, y[sl], x[sl]))
        edited[y[sl], x[sl]] = net(z)[:, 0].sigmoid().numpy() > 0.95
    return edited if bounded(int(prior.sum()), int(edited.sum())) else prior

"""Learn the reliability of a proposed patch from synthetic material transfers."""

import cv2 as cv
import numpy as np
import torch
from torch import nn

from .ring_exchange import features, proposals, train_models


def transfer(im, rng):
    # Paste a patch from another random location in the same normal photo.
    h, w = im.shape[:2]
    radius = int(rng.integers(10, 41))
    a, b = rng.integers(radius, [h - radius, w - radius], size=(2, 2))
    y, x = np.indices((radius * 2, radius * 2)) - radius
    dy, dx = rng.uniform(0.45, 1.0, size=2)
    include = (y / dy) ** 2 + (x / dx) ** 2 < radius**2
    pts = np.stack([y[include], x[include]])
    dst = tuple(pts + b[:, None])
    result = im.copy()
    result[dst] = im[tuple(pts + a[:, None])]
    mask = np.zeros((h, w), bool)
    mask[dst] = True
    return result, mask


@torch.no_grad()
def extract(im, models):
    mu, scale, nets = models
    x = (torch.from_numpy(features(im)) - mu) / scale
    a, b = [net(x).numpy()[:, :, 0] for net in nets.values()]
    z = np.minimum(a, b)
    mass, mask = proposals(z, im.shape[:2])
    if mask is None:
        return 0.0, None, None
    keep = cv.resize(np.float32(mask), z.shape[::-1], interpolation=cv.INTER_AREA) > 0.5
    keep &= z > 0
    if not keep.any():
        return mass, mask, None
    center = x.numpy()[keep]
    weights = z[keep]
    avg = np.average(center, axis=0, weights=weights)
    sd = np.sqrt(np.average((center - avg) ** 2, axis=0, weights=weights))
    scores = [
        np.log1p(mass),
        np.log1p(len(center)),
        weights.max(),
        weights.mean(),
        weights.std(),
        abs(a[keep] - b[keep]).mean(),
    ]
    return mass, mask, np.float32(np.r_[scores, avg, sd])


def fit(rows, seed):
    inputs, targets = zip(*rows, strict=True)
    x = torch.from_numpy(np.stack(inputs))
    y = torch.tensor(targets, dtype=torch.float32)
    mu = x.mean(0)
    scale = x.std(0, unbiased=False).clamp_min(0.01)
    x = (x - mu) / scale
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        net = nn.Sequential(nn.Linear(x.shape[1], 32), nn.SiLU(), nn.Linear(32, 1))
        opt = torch.optim.AdamW(net.parameters(), lr=0.004)
        for _ in range(300):
            idx = torch.randint(len(y), (128,))
            pred = net(x[idx]).ravel()
            loss = nn.functional.binary_cross_entropy_with_logits(pred, y[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
    return mu, scale, net.eval()


class Trust:
    def __init__(self, train, val, seeds=(42, 7)):
        self.models = train_models(train, seeds, widths=(24,))
        rng = np.random.default_rng(seeds[0])
        rows = []
        for im in train:
            _, _, x = extract(im, self.models)
            if x is not None:
                rows.append((x, 0.0))
            changed, truth = transfer(im, rng)
            _, mask, x = extract(changed, self.models)
            if x is not None:
                rows.append(
                    (x, float(2 * (mask & truth).sum() / (mask.sum() + truth.sum())))
                )
        self.quality = fit(rows, seeds[0])
        scores = [self.propose(im)[:2] for im in val]
        self.limits = [max(v) for v in zip(*scores, strict=True)]

    @torch.no_grad()
    def propose(self, im):
        mass, mask, x = extract(im, self.models)
        if x is None:
            return mass, 0.0, mask
        mu, scale, net = self.quality
        q = float(net((torch.from_numpy(x) - mu) / scale).sigmoid().item())
        return mass, q, mask

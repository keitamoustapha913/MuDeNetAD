"""Predict the displaced and expected paths of a bent extension together."""

import cv2 as cv
import numpy as np
import torch
from torch import nn


def generate(x, bounds, seed, n=6400):
    rng = np.random.default_rng(seed)
    start, end = bounds
    width = end - start
    center = x.shape[1] // 2
    data = []
    for j in rng.integers(len(x), size=n):
        im = x[j].copy()
        mask = np.zeros_like(im)
        if rng.random() < 0.4:
            data.append((im, mask))
            continue
        # Remove thin center line while retaining nearby clutter.
        y = im[center - 5 : center + 6, start : end + 3]
        y[:] = np.minimum(
            y,
            np.maximum(
                im[center - 6, start : end + 3], im[center + 6, start : end + 3]
            ),
        )
        base = rng.uniform(-0.07, 0.07)
        hinge = rng.integers(1, int(width * 0.66))
        length = width + rng.integers(-4, 4)
        theta = np.full(length, base)
        bent = rng.random() < 0.8
        if bent:
            amount = rng.choice([-1, 1]) * rng.uniform(0.32, 1.48)
            if rng.random() < 0.25:
                theta[hinge:] += (
                    np.linspace(1, -1.6, length - hinge)
                    * np.sign(amount)
                    * rng.uniform(0.35, 0.8)
                )
            else:
                theta[hinge:] += amount * np.linspace(
                    0, 1, length - hinge
                ) ** rng.uniform(0, 1.4)
        else:
            length = hinge
            theta = theta[:length]
        points = np.stack(
            [start - 1 + np.cos(theta).cumsum(), center + np.sin(theta).cumsum()], 1
        )
        path = np.rint(points * 16).astype("i")
        paint = np.zeros_like(im)
        cv.polylines(paint, [path], False, int(rng.integers(77, 156)), 2, cv.LINE_AA, 4)
        paint = cv.GaussianBlur(paint, (5, 5), 0.85)
        im = np.maximum(im, paint)
        if bent:
            cv.polylines(mask, [path[hinge:]], False, 1, 3, cv.LINE_8, 4)
            cv.line(
                mask,
                (start + hinge, center),
                (start + length, center + round(base * length)),
                1,
                3,
            )
        data.append((im, mask))
    return np.stack(data)


def encode(x):
    a = torch.tensor(x[:, 4:44, 42:86]).float()[:, None].sub(25).div(80).clamp(0, 2)
    y, u = torch.meshgrid(
        torch.linspace(-1, 1, 40), torch.linspace(-1, 1, 44), indexing="ij"
    )
    return torch.cat([a, y.expand(len(a), 1, -1, -1), u.expand(len(a), 1, -1, -1)], 1)


@torch.random.fork_rng(devices=[])
def train(data, seed, steps=1100):
    torch.manual_seed(seed)
    x = encode(data[:, 0])
    y = torch.tensor(data[:, 1, 4:44, 42:86]).float()
    net = nn.Sequential(
        nn.PixelUnshuffle(2),
        nn.Conv2d(12, 16, 3, padding=1),
        nn.SiLU(),
        nn.Conv2d(16, 16, 3, padding=2, dilation=2),
        nn.SiLU(),
        nn.Conv2d(16, 16, 3, padding=4, dilation=4),
        nn.SiLU(),
        nn.Conv2d(16, 12, 3, padding=1),
        nn.SiLU(),
        nn.Conv2d(12, 4, 1),
        nn.PixelShuffle(2),
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.004)
    for _ in range(steps):
        k = torch.randint(len(x), (16,))
        z = net(x[k])[:, 0]
        loss = nn.functional.binary_cross_entropy_with_logits(
            z, y[k], pos_weight=torch.tensor(2.0)
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval()


@torch.no_grad()
def predict(net, x):
    out = np.zeros_like(x, "f")
    out[:, 4:44, 42:86] = torch.cat(
        [net(encode(a))[:, 0].sigmoid() for a in np.array_split(x, 1 + len(x) // 64)]
    ).numpy()
    return out


def departure(image, bounds):
    """Measure deviations from a fitted straight centerline in thin columns."""
    start, stop = bounds
    center = len(image) // 2
    region = image[:, start + 1 : stop + 3]
    n, labels = cv.connectedComponents((region > 46).astype("B"))
    if n == 1:
        return 0.0
    base = labels[center - 3 : center + 4, :4]
    counts = np.bincount(base.ravel(), minlength=n)[1:]
    if not counts.any():
        return 0.0
    y, u = np.where(labels == 1 + counts.argmax())
    if not np.any(u < 3):
        return 0.0
    widths = np.bincount(u)
    means = np.bincount(u, weights=y) / widths.clip(min=1)
    ids = np.flatnonzero((widths > 0) & (widths < 7))
    if len(ids) < 8:
        return 0.0
    line = np.polyfit(ids, means[ids], 1)
    return float(np.std(means[ids] - np.polyval(line, ids)))


def select(old, transforms, bounds, mass, evidence, limit, typical):
    """Prefer a new outline at an existing warning. Require stronger evidence elsewhere."""
    if len(mass) == 0 or old.sum() > typical:
        return None
    for k in mass.argsort()[::-1]:
        if mass[k] <= 80 or not old.any():
            break
        local = cv.warpAffine(old.astype("B"), transforms[k], (88, 49))
        if local[:, bounds[0] - 4 :].sum() >= 0.75 * old.sum():
            return k
    if old.sum() <= 0.2 * typical and evidence.max() > limit:
        return evidence.argmax()
    return None


def gap(image, bounds):
    """Return the longest dark interval across the usual extension path."""
    start, stop = bounds
    center = len(image) // 2
    dark = image[center - 5 : center + 6, start + 1 : stop].max(0) < 45
    edges = np.r_[-1, np.flatnonzero(~dark), len(dark)]
    lengths = np.diff(edges) - 1
    j = lengths.argmax()
    return int(lengths[j]), int(start + 2 + edges[j])


def gap_mask(image, bounds):
    length, begin = gap(image, bounds)
    mid = len(image) // 2
    mask = np.zeros_like(image, bool)
    mask[mid - 2 : mid + 3, begin : begin + length] = True
    return mask

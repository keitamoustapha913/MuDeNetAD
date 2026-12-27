"""Estimate which surface proposals resemble real changes using simulated examples."""

import cv2 as cv
import numpy as np
import torch
from torch import nn

from .annulus import bands, outline
from .rind import field


def normalize(groups):
    rows = np.asarray([x for group in groups for x in group], dtype="f")
    if not rows.size:
        raise ValueError("No reference regions")
    return np.maximum(np.percentile(rows, 95, axis=0), 0.01).astype("f")


def encode(rows, scale):
    return np.log1p(np.asarray(rows, dtype="f").reshape(-1, len(scale)) / scale)


def training(record, scale):
    clean = [x for group in record["normal"] for x in group]
    matches = [
        x for t, opts in record["synthetic"] for x, h, p in opts if 8 * h >= t + p and h
    ]
    return encode(clean, scale), encode(matches, scale)


def fit(pairs, seed, linear=False):
    a, b = [
        torch.from_numpy(np.concatenate(group)) for group in zip(*pairs, strict=True)
    ]
    if not len(a) or not len(b):
        raise ValueError("Need both classes")
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        d = a.shape[1]
        net = (
            nn.Linear(d, 1)
            if linear
            else nn.Sequential(nn.Linear(d, 16), nn.SiLU(), nn.Linear(16, 1))
        )
        opt = torch.optim.AdamW(net.parameters(), lr=0.01, weight_decay=0.1)
        for _ in range(500):
            pos = b[torch.randint(len(b), (64,))]
            neg = a[torch.randint(len(a), (64,))]
            loss = (
                nn.functional.softplus(-net(pos)).mean()
                + nn.functional.softplus(net(neg)).mean()
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
        return net.eval()


@torch.no_grad()
def score(net, rows, scale):
    return net(torch.from_numpy(encode(rows, scale))).flatten().numpy()


def calibrate(net, records, scales):
    return max(
        float(score(net, [x for group in r["cal"] for x in group], scales[n]).max())
        for n, r in records.items()
    )


def choose(scores, limit):
    if not len(scores):
        return None
    j = int(np.argmax(scores))
    return j if scores[j] > limit else None


def regions(f):
    _, labels, stats, _ = cv.connectedComponentsWithStats(np.uint8(f > 0))
    mass = np.bincount(labels.ravel(), weights=f.ravel())
    avg = cv.blur(f, (3, 3))
    opts = []
    for j in np.argsort(-mass[1:], kind="stable")[:5] + 1:
        x, y, w, h, area = stats[j]
        mask = labels == j
        z = f[mask]
        local = f[max(0, y - 1) : y + h + 1, max(0, x - 1) : x + w + 1]
        opts.append(
            (
                [
                    float(a)
                    for a in (
                        mass[j],
                        z.max(),
                        max(0, avg[mask].max()),
                        area,
                        mass[j] / z.max(),
                        z.mean(),
                        z.std(),
                        area / (w * h),
                        max(w, h) / min(w, h),
                        np.maximum(0, -local).mean(),
                    )
                ],
                mask,
            )
        )
    return opts


def describe(nets, sub, rows):
    f = np.zeros(sub.shape, "f")
    f[sub] = field(nets, rows[:, None, :]).ravel()
    return regions(f)


def predict(nets, sub, net, scale, limit, im, prior):
    if prior.any():
        return prior
    opts = describe(nets, sub, bands(im, sub))
    j = choose(score(net, [x for x, _ in opts], scale), limit)
    return prior if j is None else outline(im, opts[j][1])

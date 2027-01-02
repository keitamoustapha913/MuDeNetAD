"""Recount suspected shortages using a network trained on obscured parts."""

import cv2 as cv
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from . import shared_occurrences as occ


def normalize(images, k):
    out = []
    for im in images:
        a = (
            cv.resize(
                cv.cvtColor(im, cv.COLOR_BGR2GRAY),
                (256, 192),
                interpolation=cv.INTER_AREA,
            ).astype("f")
            / 255
        )
        m = cv.blur(a, (k, k))
        out.append((a - m) / (cv.blur(a * a, (k, k)) - m * m).clip(0.0004) ** 0.5)
    return torch.from_numpy(np.stack(out))[:, None]


def sample(v, length):
    return v[torch.randint(len(v), (length,))]


@torch.random.fork_rng(devices=[])
def fit(x, points, k, n, seed, aug=True):
    torch.manual_seed(seed)
    b = len(x)
    net = nn.Sequential(
        nn.Conv2d(1, 16, 5, padding=2),
        nn.SiLU(),
        nn.Conv2d(16, 16, 5),
        nn.SiLU(),
        nn.Conv2d(16, 1, k - 4),
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.004)
    pts = (points * 2).long()
    patches = x[:, 0].unfold(1, k, 1).unfold(2, k, 1)
    valid = torch.ones(patches.shape[:3], dtype=torch.bool)
    for i, coords in enumerate(pts[:, :n]):
        for y, u in coords:
            valid[i, max(0, y - k) : y, max(0, u - k) : u] = False
    pool = valid.nonzero()
    pos = patches[
        torch.arange(b)[:, None], pts[:, :n, 0] - k // 2, pts[:, :n, 1] - k // 2
    ].flatten(0, 1)
    neg = patches[
        torch.arange(b)[:, None], pts[:, n:, 0] - k // 2, pts[:, n:, 1] - k // 2
    ].flatten(0, 1)
    for j in range(240):
        obj = sample(pos, 48)
        bg = torch.cat([sample(neg, 24), patches[tuple(sample(pool, 24).T)]])
        width = torch.randint(0, k // 2 + 1, (48, 1, 1))
        if aug:
            obj = torch.where(torch.arange(k) < width, bg, obj)
        a, c = net(torch.cat([obj, bg])[:, None].rot90(j % 4, (-1, -2))).chunk(2)
        loss = (F.softplus(-a) + F.softplus(c)).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval()


@torch.no_grad()
def scan(net, x, area, k):
    inside = torch.tensor(cv.resize(area.astype("B"), x.shape[-2:][::-1]) > 0)
    r = k // 2
    valid = inside[r:-r, r:-r]
    rows = []
    for batch in x.split(4):
        z = sum(net(batch.rot90(j, (-1, -2))).rot90(-j, (-1, -2)) for j in range(4)) / 4
        rows.append(occ.ranked(z.masked_fill(~valid, -1000), k))
    return tuple(torch.cat(group) for group in zip(*rows, strict=True))


def window(shape, point, k):
    """Project the candidate patch to the original image, clipping at its border."""
    y, x = point
    r = k // 2
    region = np.zeros((192, 256), "B")
    region[max(0, y - r) : y + r + 1, max(0, x - r) : x + r + 1] = 1
    return cv.resize(region, shape[::-1], interpolation=cv.INTER_NEAREST) > 0


def corrections(
    images, healthy, points, nt, k, n, seed, area, raw, xy, probs, confidence
):
    width = 2 * k - 1
    candidates = torch.where(raw == 1)[0].tolist()
    train = normalize(healthy[:nt], width)
    query = normalize(healthy[nt:] + [images[i] for i in candidates], width)
    nv = len(healthy) - nt
    for aug in (False, True):
        net = fit(train, points[:nt], width, n, seed, aug)
        scores, centers = scan(net, query, area, width)
        limit = scores[:nv, n].quantile(0.95).clamp_min(0)
        changes = {}
        for j, i in enumerate(candidates, nv):
            if scores[j, n - 1] > limit:
                changes[i] = window(area.shape, centers[j, n - 1].tolist(), width)
        yield "obscured" if aug else "intact", float(limit), changes
    combined = changes.copy()
    for i in torch.where(raw == 3)[0].tolist():
        value, j = probs[i, :n].amax(1).min(0)
        if value < confidence:
            combined[i] = window(area.shape, (xy[i, j] * 2).long().tolist(), width)
    yield "joint", float(limit), combined

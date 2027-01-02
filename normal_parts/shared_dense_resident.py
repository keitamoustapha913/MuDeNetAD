"""Remove a recognizable occupant only when the remaining shape looks unfamiliar."""

import cv2 as cv
import numpy as np
import torch
from torch import nn

from .shared_dense_objects import objects


def largest(mask):
    n, labels, stats, _ = cv.connectedComponentsWithStats(mask.astype("B"))
    if n == 1:
        return np.zeros_like(mask, bool)
    return labels == (1 + stats[1:, 4].argmax())


def hull(mask):
    points = cv.findNonZero(mask.astype("B"))
    if points is None:
        return np.zeros_like(mask, bool)
    return cv.fillConvexPoly(np.zeros_like(mask, "B"), cv.convexHull(points), 1) > 0


def rotate(mask, side):
    y, x = np.where(mask)
    if len(x) < 2:
        return np.zeros((side, side), "f")
    axis = np.linalg.eigh(np.cov(np.stack([x, y])))[1][:, -1]
    angle = np.degrees(np.arctan2(axis[1], axis[0]))
    center = np.array([x.mean(), y.mean()])
    mat = cv.getRotationMatrix2D(tuple(center), angle, 1)
    mid = side // 2
    mat[:, 2] += mid - center
    crop = cv.warpAffine(mask.astype("f"), mat, (side, side))
    if crop[:, :mid].sum() < crop[:, mid + 1 :].sum():
        crop = crop[:, ::-1]
    return crop


def normalize(mask, scale=True):
    crop = rotate(mask, 33)
    if not scale:
        return crop.copy()
    x, y, w, h = cv.boundingRect((crop > 0.4).astype("B"))
    if w * h == 0:
        return crop.copy()
    return cv.resize(crop[y : y + h, x : x + w], (33, 33))


def shapes(masks):
    for m in masks:
        _, _, labels, ids = objects(m)
        for i in ids:
            yield labels == i


def examples(masks):
    templates = []
    groups = [[], []]
    sizes = []
    for b in shapes(masks):
        sizes.append(b.sum())
        templates.append(rotate(b, 41))
        filled = hull(b)
        for scaled, rows in zip((False, True), groups, strict=True):
            rows.append([normalize(b, scaled), normalize(filled, scaled)])
    if not sizes:
        raise ValueError("No recurring components")
    return (
        np.median(sizes),
        np.median(templates, axis=0),
        [np.stack(rows) for rows in groups],
    )


def bank(template):
    mid = len(template) // 2
    return [
        cv.warpAffine(
            template, cv.getRotationMatrix2D((mid, mid), a, 1), template.shape
        )
        for a in range(0, 360, 5)
    ]


def match(mask, patterns):
    pad = len(patterns[0]) // 2
    x = cv.copyMakeBorder(mask.astype("f"), pad, pad, pad, pad, cv.BORDER_CONSTANT)
    scores = []
    for p in patterns:
        a = cv.matchTemplate(x, p, cv.TM_CCORR)
        _, s, _, loc = cv.minMaxLoc(a)
        scores.append((s / p.sum(), loc))
    i = int(np.argmax([s for s, _ in scores]))
    s, (u, v) = scores[i]
    out = np.zeros_like(x)
    out[v : v + 2 * pad + 1, u : u + 2 * pad + 1] = patterns[i]
    return s, out[pad:-pad, pad:-pad] > 0.4


@torch.random.fork_rng(devices=[])
def fit(x, seed, steps=250):
    torch.manual_seed(seed)
    x = torch.tensor(x).reshape(-1, 1089)
    y = torch.arange(len(x)) % 2
    net = nn.Sequential(nn.Linear(1089, 32), nn.SiLU(), nn.Linear(32, 1))
    opt = torch.optim.AdamW(net.parameters(), lr=0.002)
    for _ in range(steps):
        k = torch.randint(len(x), (64,))
        loss = nn.functional.binary_cross_entropy_with_logits(
            net(x[k])[:, 0], y[k].float()
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval()


def solidity(mask):
    return mask.sum() / max(1, hull(mask).sum())


def remainder(mask, old, patterns, typical):
    """Review a warning consistent with two bodies of the recurring size."""
    k = old[::2, ::2]
    if not 1.5 * typical < k.sum() < 2.5 * typical:
        return None
    a = mask & k
    if a.sum() < k.sum() * 0.85:
        return None
    x, y, w, h = cv.boundingRect(a.astype("B"))
    region = np.s_[y : y + h, x : x + w]
    score, known = match(a[region], patterns)
    if score < 0.8:
        return None
    out = np.zeros_like(mask)
    out[region] = largest(a[region] & ~known)
    if out.sum() < 0.5 * typical:
        return None
    return out


@torch.no_grad()
def classify(mask, models, limit):
    raw, scaled = [
        float(net(torch.tensor(normalize(mask, flag).reshape(1, -1))).item())
        for net, flag in zip(models, (False, True), strict=True)
    ]
    return raw, scaled, solidity(mask) > limit


def outline(mask):
    return mask.repeat(2, axis=0).repeat(2, axis=1)

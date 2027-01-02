"""Recognize damage to either end of a recurring component from aligned healthy views."""

import cv2 as cv
import numpy as np
import torch
from torch import nn

from .shared_dense_extension import poses, project
from .shared_pigment import evidence


def crops(image, mask):
    for mat in poses(mask):
        mat[0, 2] += 56
        yield cv.warpAffine(image, mat, (161, 49)), mat


def prep(x):
    a = torch.tensor(x[:, 6:43, 16:145].copy(), dtype=torch.float32)
    g = a[:, :, :, 1]
    d = a[:, :, :, 2] - a[:, :, :, 0]
    return torch.stack([g / 130 - 0.2, d / 140], 1)


def encode(t):
    a = nn.functional.avg_pool2d(t, (3, 3), stride=3).flatten(1)
    return a


@torch.random.fork_rng(devices=[])
def fit(x, seed, steps=600):
    torch.manual_seed(seed)
    # Set the simulated cuts from the healthy median shape before normalization.
    left, right = ends(x)
    w = np.median(widths(x)[:, 70:90])
    if w <= 0:
        raise ValueError("No recurring body width")
    x = prep(x)
    net = nn.Sequential(
        nn.Linear(encode(x[:1]).shape[1], 64),
        nn.SiLU(),
        nn.Linear(64, 32),
        nn.SiLU(),
        nn.Linear(32, 3),
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.002)
    yy, u = torch.meshgrid(torch.arange(-18, 19), torch.arange(-64, 65), indexing="ij")

    def r():
        return torch.rand((64, 1, 1))

    label = torch.arange(64) % 4
    label[label == 3] = 0
    for _ in range(steps):
        a = x[torch.randint(len(x), (64,))].clone()
        rev = label == 2
        a[rev] = a[rev].flip((-2, -1))
        cut = (abs(u - (left - 80)) <= w * 0.6) & (abs(yy) > w * (0.4 + r() * 0.2))
        chip = (abs(u - (80 - right)) <= w * 0.6) & (abs(yy) > w * (0.5 + r() * 0.4))
        mask = (cut & (label == 1)[:, None, None]) | (chip & rev[:, None, None])
        a = torch.where(mask[:, None], torch.randn_like(a) * 0.025, a)
        a = torch.roll(
            a,
            (int(torch.randint(-2, 3, (1,))), int(torch.randint(-2, 3, (1,)))),
            (-2, -1),
        )
        loss = nn.functional.cross_entropy(net(encode(a)), label)
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval()


@torch.no_grad()
def scores(net, x):
    s = net(encode(prep(x))).numpy()
    return s[:, 1:] - s[:, 0, None]


def widths(x):
    b, g, r = x[:, 7:42].astype("f").transpose(3, 0, 1, 2)
    return ((r - b > 50) & (g - b > 24)).sum(1)


def ends(x):
    """Locate both width peaks in the median profile."""
    w = np.median(widths(x), 0)
    mid = len(w) // 2
    left = w[:mid].argmax()
    right = w[mid:].argmax() + mid
    if not left < mid < right:
        raise ValueError("No distinct ends")
    return int(left), int(right)


def ratio(x, left):
    w = widths(x)
    return w[:, left - 6 : left + 8].max(1) / w[:, 70:90].mean(1).clip(min=1)


def outlines(x, peaks):
    b, g, r = np.median(x, axis=0).astype("f").transpose(2, 0, 1)
    typical = (r - b > 50) & (g - b > 24)
    u = np.arange(typical.shape[1])
    left, right = peaks
    thin = typical & (abs(u - left) <= 4)
    broad = (typical & (abs(u - right) <= 4))[::-1, ::-1].copy()
    return thin, broad


def review(old, mat, outline, right, reversed_end):
    if old.any():
        local = cv.warpAffine(old.astype("B"), mat, (161, 49))
        if not reversed_end or local[:, right:].sum() < 0.75 * old.sum():
            return old
    return project(outline, mat, old.shape)


def pigment(image, ref, limit, typical):
    """Only revisit compact marks with color well outside the healthy palette."""
    d = evidence(ref, image)
    if d.max() <= 6 * limit:
        return None
    mark = d > 2 * limit
    if mark.sum() > typical:
        return None
    return mark

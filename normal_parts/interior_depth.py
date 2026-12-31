"""Predict distance to a material edge from neighboring healthy appearance."""

import cv2 as cv
import numpy as np
import torch

from . import interior_flow as flow


def context_inputs(im):
    g = im.astype("f") / 255
    cols = [g, np.max(g, 2, keepdims=True) - np.min(g, 2, keepdims=True)]
    x = np.dstack(cols)
    a = []
    for w in [13, 35, 61, 97]:
        m = cv.blur(x, (w, w), borderType=cv.BORDER_CONSTANT)
        v = cv.blur(x * x, (w, w), borderType=cv.BORDER_CONSTANT) - m * m
        a.extend([m[::3, ::3], np.sqrt(v.clip(0))[::3, ::3]])
    return np.dstack(a)


def fade(im, rng):
    n, m = im.shape[:2]
    support = np.zeros((n, m), "B")
    for _ in range(10):
        cv.circle(
            support,
            (int(rng.integers(m)), int(rng.integers(n))),
            int(rng.integers(8, 28)),
            1,
            -1,
        )
    gray = cv.cvtColor(im, cv.COLOR_BGR2GRAY)
    out = im.copy()
    out[support > 0] = gray[support > 0, None]
    return out


def learn(train, mask, margin, seed, *, augment=True):
    rng = np.random.default_rng(seed)
    noise = np.random.default_rng(seed)
    border = flow.border_distance(mask)[::3, ::3]
    rows = []
    targets = []
    for im in train:
        pts = rng.integers(border.size, size=512)
        target = np.minimum(border, flow.depth(im)[::3, ::3]).flatten()[pts]
        views = (im, fade(im, noise)) if augment else (im,)
        for view in views:
            rows.append(context_inputs(view).reshape(border.size, -1)[pts])
            targets.append(target)
    x = torch.from_numpy(np.concatenate(rows))
    y = torch.tensor(np.concatenate(targets), dtype=torch.float32) / margin
    mu = x.mean(0)
    sd = x.std(0).clamp_min(0.01)
    x = (x - mu) / sd
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        nn = torch.nn
        net = nn.Sequential(
            nn.Linear(x.shape[1], 64),
            nn.SiLU(),
            nn.Linear(64, 32),
            nn.SiLU(),
            nn.Linear(32, 1),
        )
        opt = torch.optim.AdamW(net.parameters(), lr=0.004)
        for _ in range(1200):
            idx = torch.randint(len(y), (512,))
            loss = nn.functional.smooth_l1_loss(net(x[idx]).flatten(), y[idx], beta=0.1)
            opt.zero_grad()
            loss.backward()
            opt.step()

    @torch.no_grad()
    def field(im):
        inp = torch.from_numpy(context_inputs(im))
        return net((inp - mu) / sd).squeeze(-1).numpy()

    return field


def calibrate(model, valid, part, margin):
    """Allow for overestimation of interior depth on healthy validation images."""
    border = flow.border_distance(part)[::3, ::3]
    roi = part[::3, ::3]
    errors = []
    for im in valid:
        depth = np.minimum(border, flow.depth(im)[::3, ::3])
        errors.append((model(im) - depth / margin)[roi])
    return 1 + max(0.0, float(np.percentile(np.concatenate(errors), 90)))


def fit(train, valid, mask, margin, *, augment=True, seed=42):
    crop = flow.region(mask)
    part = mask[crop]
    model = learn((im[crop] for im in train), part, margin, seed, augment=augment)
    limit = calibrate(model, (im[crop] for im in valid), part, margin)
    return lambda im: model(im) > limit

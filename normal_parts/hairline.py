"""Learn narrow shadow changes against moving material on normal products."""

import cv2 as cv
import numpy as np
import torch
from torch import nn

from .mould import gray


def detail(v):
    return cv.morphologyEx(
        v, cv.MORPH_BLACKHAT, cv.getStructuringElement(cv.MORPH_ELLIPSE, (7, 7))
    )


def reference(images):
    g = np.stack([gray(im) for im in images])
    d = np.stack([detail(v) for v in g])
    return g.mean(0), g.std(0), d.mean(0), d.std(0), images.mean(0, dtype="f")


def candidates(ref, v):
    _, sd, a, b, _ = ref
    f = cv.blur((detail(v) - a) / (b + 1) / (1 + sd * 0.15), (5, 5))
    peaks = np.where((f == cv.dilate(f, np.ones((21, 21), "B"))) & (f > 0))
    idx = f[peaks].argsort()[::-1][:12]
    return np.stack([a[idx] for a in peaks], 1)


def sample(ref, im, pts):
    y, x = pts.T
    i = np.arange(-8, 9)
    row = (y[:, None, None] + i[None, :, None]).clip(0, im.shape[0] - 1)
    col = (x[:, None, None] + i[None, None, :]).clip(0, im.shape[1] - 1)
    z = im[row, col] - ref[4][row, col]
    color = np.abs(z - z.mean(3, keepdims=True)).mean(3)
    return np.stack([gray(im)[row, col], *[a[row, col] for a in ref[:4]], color], 1)


def describe(batch):
    v, mu, sd, a, b, c = batch.transpose(1, 0, 2, 3)
    f = (np.stack([detail(patch) for patch in v]) - a) / (b + 1) / (1 + 0.15 * sd)

    def crop(t):
        return t[:, 4:-4, 4:-4]

    def avg(t):
        return crop(t).mean((1, 2))

    def std(t):
        return crop(t).std((1, 2))

    peak = f[:, 6:-6, 6:-6].mean((1, 2))
    return np.column_stack(
        [
            peak,
            avg(c),
            std(c),
            avg(sd),
            std(mu),
            avg(b),
            std(v),
            avg(mu - v),
            avg(f),
            avg(abs(v - mu)),
            avg(mu),
            avg(v),
        ]
    )


def examples(ref, images):
    rng = np.random.default_rng(42)
    rows = []
    for im in images[::3]:
        pts = candidates(ref, gray(im))
        rows.append(
            sample(ref, im, np.vstack([pts, rng.integers(im.shape[:2], size=(12, 2))]))
        )
    return np.concatenate(rows)


def practice(rows, rng):
    n = len(rows)
    y, x = np.indices((17, 17), dtype="f") - 8
    a = rng.uniform(0, np.pi, (n, 1, 1))
    u = x * np.cos(a) + y * np.sin(a)
    v = y * np.cos(a) - x * np.sin(a)
    bend = rng.uniform(-0.05, 0.05, (n, 1, 1))
    d = ((v + bend * u * u) / rng.uniform(0.5, 2, (n, 1, 1))) ** 2 + (
        u / rng.uniform(4, 14, (n, 1, 1))
    ) ** 2
    out = rows.copy()
    out[:, 0] *= 1 - rng.uniform(0.25, 0.9, (n, 1, 1)) * np.exp(-d)
    return out


def fit(rows, seed):
    rng = np.random.default_rng(seed)
    x = torch.from_numpy(
        np.concatenate([describe(rows), describe(practice(rows, rng))])
    )
    y = torch.arange(len(x)) >= len(rows)
    mean = x.mean(0)
    scale = x.std(0).clamp_min(0.01)
    x = (x - mean) / scale
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        model = nn.Sequential(
            nn.Linear(x.size(1), 32),
            nn.SiLU(),
            nn.Linear(32, 16),
            nn.SiLU(),
            nn.Linear(16, 1),
        )
        opt = torch.optim.AdamW(model.parameters(), lr=0.004)
        for _ in range(800):
            idx = torch.randint(len(x), (256,))
            loss = nn.functional.binary_cross_entropy_with_logits(
                model(x[idx])[:, 0], y[idx].float()
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
    return model.eval(), mean, scale


@torch.no_grad()
def scores(net, features):
    z = np.zeros(len(features), dtype="f")
    if net is not None:
        model, mean, scale = net
        z = model((torch.from_numpy(features) - mean) / scale)[:, 0].numpy()
    f, c = features[:, :2].T
    ratio = f / (c + 2)
    return np.stack([f, ratio, z, ratio / (features[:, 9] + 20)], 1)


def outline(im, pt, pad=6):
    y, x = pt
    mask = np.zeros(im.shape[:2], "B")
    sl = np.s_[max(0, y - 12) : y + 13, max(0, x - 12) : x + 13]
    d = detail(gray(im))[sl]
    local = d[
        max(0, min(y, 12) - 2) : min(y, 12) + 3, max(0, min(x, 12) - 2) : min(x, 12) + 3
    ]
    threshold = local.max() * 0.25
    _, labels = cv.connectedComponents(np.uint8(d > threshold))
    label = labels[min(y, 12), min(x, 12)]
    if not label:
        i, j = np.unravel_index(local.argmax(), local.shape)
        label = labels[max(0, min(y, 12) - 2) + i, max(0, min(x, 12) - 2) + j]
    if label:
        mask[sl] = labels == label
    k = 2 * pad + 1
    return cv.dilate(mask, cv.getStructuringElement(cv.MORPH_ELLIPSE, (k, k))).astype(
        bool
    )


MODES = ("detail", "color", "neural", "local", "joint")


def select(values, cut, mode="local", factor=2):
    if not len(values):
        return None
    values = np.asarray(values)
    f, ratio, z, local = values.T
    if mode == "detail":
        idx = np.argmax(f)
        return int(idx) if f[idx] > cut[0] else None
    if mode == "neural":
        idx = np.argmax(z)
        return int(idx) if z[idx] > cut[2] else None
    ok = ratio > factor * cut[1]
    if mode in ("local", "joint"):
        ok &= local > cut[3]
    if mode == "joint":
        ok &= z > 0
    if mode not in MODES:
        raise ValueError(mode)
    return int(np.where(ok, ratio, -np.inf).argmax()) if ok.any() else None


def calibrate(ref, validation):
    cut = np.zeros(4)
    for im in validation:
        pts = candidates(ref, gray(im))
        if len(pts):
            values = scores(None, describe(sample(ref, im, pts)))
            cut = np.maximum(cut, values.max(0))
    if cut[1] <= 0 or cut[3] <= 0:
        raise ValueError("No positive normal detail scores")
    return cut


def predict(ref, cut, image, prior):
    if prior.any():
        return prior
    pts = candidates(ref, gray(image))
    if not len(pts):
        return prior
    values = scores(None, describe(sample(ref, image, pts)))
    j = select(values, cut)
    return prior if j is None else outline(image, pts[j])

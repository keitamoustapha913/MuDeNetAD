"""Find rare dominant colors and localize them using synthetic casts."""

import cv2 as cv
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .data import load_normals, read

POLICIES = ("chroma_outline", "tint_core", "tint_context")


def features(im):
    b, g, r = cv.split(im.astype("f"))
    l = (b + g + r) / 3
    z = np.dstack((l, r - b, 2 * g - r - b, abs(l - cv.blur(l, (5, 5)))))
    fs = []
    for k in [3, 11, 23]:
        u = cv.blur(z, (k, k))
        fs.extend([u, np.maximum(cv.blur(z * z, (k, k)) - u * u, 0) ** 0.5])
    return np.dstack(fs)


def samples(ims, roi, seed):
    rng = np.random.default_rng(seed)
    y, x = np.nonzero(roi)
    data = []
    for i in range(1200):
        j = rng.integers(len(y))
        h, w = np.array(ims.shape[1:3]) - 80
        r, c = np.clip([y[j] - 40, x[j] - 40], [0, 0], [h, w])
        im = ims[rng.integers(len(ims)), r : r + 80, c : c + 80].astype("f")
        m = np.zeros((80, 80), "B")
        cv.ellipse(
            m,
            (40, 40),
            tuple(rng.integers(6, 35, 2)),
            rng.uniform(0, 180),
            0,
            360,
            1,
            -1,
        )
        a = cv.GaussianBlur(m.astype("f"), (9, 9), rng.uniform(0.5, 2))
        # Preserve average intensity before clipping, with stronger shifts on highlights.
        shift = rng.standard_normal(3)
        shift -= shift.mean()
        shift *= rng.uniform(8, 55) / max(np.linalg.norm(shift), 1e-6)
        z = np.clip(
            im + a[:, :, None] * shift * (0.25 + im.mean(2)[:, :, None] / 128), 0, 255
        )
        idx = rng.integers(10, 70, (2, 256))
        data.append((features(z.astype("f"))[tuple(idx)], m[tuple(idx)]))
    return [torch.from_numpy(np.concatenate(z)).float() for z in zip(*data)]


@torch.random.fork_rng(devices=[])
def fit(ims, roi, seed):
    x, y = samples(ims, roi, seed)
    mu = x.mean(0)
    sd = x.std(0).clip(0.01)
    x = (x - mu) / sd
    torch.manual_seed(seed)
    net = nn.Sequential(
        nn.Linear(24, 48), nn.SiLU(), nn.Linear(48, 24), nn.SiLU(), nn.Linear(24, 1)
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.004)
    for _ in range(1600):
        j = torch.randint(len(x), (768,))
        loss = F.binary_cross_entropy_with_logits(net(x[j]).flatten(), y[j])
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval(), mu, sd


@torch.no_grad()
def logits(im, model):
    net, mu, sd = model
    x = features(im)[::2, ::2]
    return net((torch.from_numpy(x) - mu) / sd).squeeze(-1).numpy()


def contrast(im, channel):
    a, b, c = cv.split(np.roll(im, -int(channel), axis=-1).astype("f"))
    return a - np.maximum(b, c)


def strength(im, channel, cap):
    return cv.blur(contrast(im, channel).clip(0, cap), (7, 7))


def calibrate(train, val, roi):
    # Find the channel that least often dominates in normal inventory regions.
    support = roi[::4, ::4]
    if not support.any() or not len(train) or not len(val):
        return None
    pixels = np.concatenate([im[::4, ::4][support] for im in train])
    channel = np.bincount(pixels.argmax(1), minlength=3).argmin()
    cap = np.percentile(contrast(pixels[:, None], channel), 99.8)
    if cap <= 0:
        return None

    def maximum(images):
        return max(
            strength(im, channel, cap)[::2, ::2][roi[::2, ::2]].max() for im in images
        )

    limit = max(maximum(train), maximum(val))
    return channel, cap, limit


def outline(q, z, cap, h=5):
    p = cv.resize(cv.blur(z.clip(-6, 6), (3, 3)), q.shape[::-1])
    _, lab = cv.connectedComponents((p > 0).astype("B"))
    seeds = np.unique(lab[q > cap * 0.6])
    mask = np.isin(lab, seeds[seeds > 0]).astype("B")
    return cv.morphologyEx(mask, cv.MORPH_CLOSE, np.ones((h, h), "B")) > 0


def predict(im, roi, gate, nets, unit):
    channel, cap, limit = gate
    q = strength(im, channel, cap) * roi
    if q[::2, ::2].max() <= limit:
        return None, None
    z = np.mean([logits(im, net) for net in nets], 0)
    core = outline(q, z, cap)
    if not core.any():
        return None, None
    if core.sum() >= unit**2:
        return core, core
    # Small responses may cover only the brightest portion of the stain.
    radius = max(1, round(unit / 4))
    near = cv.dilate(core.astype("B"), np.ones((2 * radius + 1,) * 2, "B")) > 0
    return core, near & outline(q, z + 2, cap)


def inspect(root, paths, reviewer, seed):
    train = load_normals(root / "train/good")
    val = load_normals(root / "validation/good")
    if min(train.shape[1:3]) < 80:
        return
    roi = reviewer.roi.repeat(2, 0).repeat(2, 1)[: train.shape[1], : train.shape[2]]
    gate = calibrate(train, val, roi)
    if gate is None:
        return
    nets = [fit(train, roi, seed + j) for j in range(3)]
    for path in paths:
        yield predict(read(path), roi, gate, nets, reviewer.unit)

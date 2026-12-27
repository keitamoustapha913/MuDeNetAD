"""Learn local changes in the relationships between color and texture."""

import cv2 as cv
import numpy as np
import torch
from torch import nn

SIDE = 192


def small(im):
    return cv.resize(im, (SIDE, SIDE), interpolation=cv.INTER_AREA)


def keys(im):
    y, x = np.indices(im.shape[:2], dtype="i")
    region = y // 24 * 8 + x // 24

    def code(v):
        b, g, r = cv.split(v.astype("i") // 16)
        return b * 256 + g * 16 + r

    pixel = code(im)
    yield pixel * 4096 + code(cv.blur(im, (11, 11))), 4096**2
    yield region * 4096 + pixel, 64 * 4096
    gray = cv.cvtColor(im, cv.COLOR_BGR2GRAY).astype("f")
    for w in (5, 15):
        avg = cv.blur(gray, (w, w))
        sd = np.sqrt(np.maximum(0, cv.blur(gray**2, (w, w)) - avg**2))
        texture = (sd / 5).astype("i").clip(0, 15)
        mean = code(cv.blur(im, (w, w)))
        yield (region * 4096 + mean) * 16 + texture, 64 * 4096 * 16
        yield mean * 16 + texture, 4096 * 16


def learn(train):
    hist = [np.zeros(n, "i") for _, n in keys(train[0])]
    for im in train:
        for h, (k, _) in zip(hist, keys(im), strict=True):
            np.add.at(h, k, 1)
    return [1 / np.sqrt(1 + h.astype("f")) for h in hist]


def evidence(hist, im):
    return np.stack([h[k] for h, (k, _) in zip(hist, keys(im), strict=True)])


def examples(hist, photos):
    rng = np.random.default_rng(128)
    xs = []
    ys = []
    y, x = np.indices((40, 40))
    for im in photos:
        modified = im.copy()
        crops = []
        for i in range(4):
            for j in range(4):
                a, b = rng.integers(4, 8, 2) + [48 * i, 48 * j]
                crop = modified[a : a + 40, b : b + 40]
                cx, cy = rng.integers(12, 28, 2)
                u, v = rng.uniform(1, 11, 2)
                m = ((x - cx) / u) ** 2 + ((y - cy) / v) ** 2 < 1
                alpha = rng.uniform(0.35, 1)
                if j == 0:
                    m[:] = False
                elif j == 1:
                    crop[m] = np.clip(
                        crop[m].astype("f") + rng.uniform(-125, 125), 0, 255
                    )
                elif j == 2:
                    crop[m] = (1 - alpha) * crop[m] + alpha * rng.uniform(0, 255, 3)
                else:
                    crop[m] = np.roll(im, (64, 64), axis=(0, 1))[
                        a : a + 40, b : b + 40
                    ][m]
                crops.append((a, b, m))
        z = evidence(hist, modified)
        for a, b, m in crops:
            xs.append(z[:, a : a + 40, b : b + 40])
            ys.append(m)
    return torch.from_numpy(np.stack(xs)), torch.tensor(
        np.stack(ys), dtype=torch.float32
    )


def fit(sets, seed, steps=250):
    x, y = sets
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        net = nn.Sequential(
            nn.Conv2d(x.size(1), 12, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(12, 12, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(12, 1, 3, padding=1),
        )
        opt = torch.optim.AdamW(net.parameters(), lr=0.008)
        for _ in range(steps):
            i = torch.randint(len(y), (16,))
            loss = nn.functional.binary_cross_entropy_with_logits(
                net(x[i])[:, 0], y[i], pos_weight=torch.tensor(5.0)
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
    return net.eval()


@torch.no_grad()
def fields(hist, im, nets):
    z = torch.from_numpy(evidence(hist, im))[None]
    return {s: nn.functional.softplus(net(z)[0, 0]).numpy() for s, net in nets.items()}


def peak(f):
    return np.array([cv.blur(f, (w, w)).max() for w in (3, 9)])


def train_models(train, seeds):
    if len(train) <= 80:
        raise ValueError("Need more than 80 normal examples")
    photos = [small(im) for im in train]
    hist = learn(photos[:-80])
    sets = examples(hist, photos[-80:])
    return hist, {s: fit(sets, s) for s in seeds}


def calibrate(hist, nets, val):
    peaks = [fields(hist, small(im), nets) for im in val]
    return {s: np.array([peak(v[s]) for v in peaks]).max(0).clip(1e-6) for s in nets}


def select(a, b, size, prior, area, method="blank"):
    if not size:
        return False
    if method == "spatial":
        return not prior and a > 1 and b > 1.2
    if not prior:
        return {"either": max(a, b), "wide": b, "narrow": a}.get(method, min(a, b)) > 1
    if method == "all":
        return min(a, b) > 1
    if method == "local":
        return min(a, b) > 1 and size < 0.04 * area
    if method == "shrink":
        return min(a, b) > 0.5 and 10 * size < prior < 0.25 * area
    return False


def inspect(train, val, photos, prior, seed, method="spatial", cut=0.35):
    from .site_route import discover_route

    if method == "spatial" and discover_route(train, val)[0] != "spatial":
        yield from prior
        return
    hist, nets = train_models(train, (seed,))
    limits = calibrate(hist, nets, val)[seed]
    for im, old in zip(photos, prior, strict=True):
        f = fields(hist, small(im), nets)[seed]
        a, b = (round(float(v), 6) for v in peak(f) / limits)
        m = cv.resize(f, im.shape[1::-1]) > cut * f.max()
        yield m if select(a, b, int(m.sum()), int(old.sum()), old.size, method) else old

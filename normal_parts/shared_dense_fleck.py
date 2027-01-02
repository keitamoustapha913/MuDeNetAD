"""Find connected fine texture and estimate its boundary using simulated overlays."""

import cv2 as cv
import numpy as np
import torch
from torch import nn


def field(image):
    a = image.astype("f")
    gray = cv.cvtColor(a, cv.COLOR_BGR2GRAY)
    chroma = a[:, :, 2] - a[:, :, 0]
    high = np.minimum(12, abs(chroma - cv.GaussianBlur(chroma, (5, 5), 0.9)))
    return cv.blur(high * (gray < 110) * (abs(chroma) > 12), (15, 15))


def region(score, level=1.6):
    n, labels = cv.connectedComponents((score > level).astype("B"))
    mass = np.bincount(labels.ravel(), weights=(score - level).ravel(), minlength=n)
    mass[0] = 0
    j = mass.argmax()
    return (labels == j) & (j != 0), mass[j]


def direct(image, mask):
    g = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
    background = np.bincount(g.ravel()).argmax()
    core = mask & (g >= background + 8)
    return (
        cv.morphologyEx(
            core.astype("B"),
            cv.MORPH_CLOSE,
            cv.getStructuringElement(cv.MORPH_ELLIPSE, (7, 7)),
        )
        > 0
    )


def features(image, mask):
    a = image.astype("f")
    g = cv.cvtColor(a, cv.COLOR_BGR2GRAY)
    d = a[:, :, 2] - a[:, :, 0]
    x = np.stack(
        [
            g / 128,
            d / 128,
            abs(d) / 64,
            abs(g - cv.GaussianBlur(g, (5, 5), 0.9)) / 12,
            abs(d - cv.GaussianBlur(d, (5, 5), 0.9)) / 12,
            mask,
        ],
        2,
    ).astype("f")
    return np.concatenate([x, cv.blur(x, (3, 3)), cv.blur(x, (9, 9))], 2)


def simulate(crop, rng):
    h, w = crop.shape[:2]
    m = np.zeros((h, w), "B")
    center = (w // 2, h // 2)
    cv.ellipse(
        m,
        center,
        (int(rng.integers(5, 16)), int(rng.integers(16, 31))),
        rng.uniform(0, 180),
        0,
        360,
        1,
        -1,
    )
    if rng.random() < 0.25:
        cv.circle(m, center, int(rng.integers(3, 8)), 0, -1)
    tex = rng.uniform(0, 1, (h, w)).astype("f")
    tex = cv.GaussianBlur(tex, (5, 5), rng.uniform(0.35, 1.3))
    strength = np.clip((tex - 0.5) * rng.uniform(1, 3) + 0.5, 0.04, 1)
    color = rng.uniform(20, 240, 3)
    fill = strength[..., None] * color
    alpha = cv.GaussianBlur(m.astype("f"), (5, 5), rng.uniform(0.4, 1.1))
    im = (crop + (fill - crop) * alpha[..., None]).astype("B")
    rough = cv.blur(m.astype("f"), (15, 15)) > rng.uniform(0.14, 0.55)
    return im, rough, m


def examples(images, seed=42):
    rng = np.random.default_rng(seed)
    rows = []
    for im in images:
        for _ in range(3):
            y, x = rng.integers(np.array(im.shape[:2]) - 63)
            a, rough, m = simulate(im[y : y + 64, x : x + 64], rng)
            ids = rng.choice(m.size, 384, replace=False)
            rows.append(np.c_[features(a, rough).reshape(-1, 18)[ids], m.ravel()[ids]])
    return np.concatenate(rows)


@torch.random.fork_rng(devices=[])
def fit(rows, seed, steps=800):
    torch.manual_seed(seed)
    x = torch.tensor(rows, dtype=torch.float32)
    net = nn.Sequential(
        nn.Linear(18, 32), nn.SiLU(), nn.Linear(32, 16), nn.SiLU(), nn.Linear(16, 1)
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.004)
    for _ in range(steps):
        batch = x[torch.randint(len(x), (1024,))]
        loss = nn.functional.binary_cross_entropy_with_logits(
            net(batch[:, :18])[:, 0], batch[:, 18]
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval()


@torch.no_grad()
def refine(net, image, mask):
    area = cv.dilate(mask.astype("B"), np.ones((9, 9), "B")) > 0
    out = np.zeros_like(mask)
    if area.any():
        x = torch.tensor(features(image, mask)[area])
        out[area] = net(x)[:, 0].numpy() > 0
    return out

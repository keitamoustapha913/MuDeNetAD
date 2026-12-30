"""Learn to correct approximate material outlines using simulated chroma shifts."""

import cv2 as cv
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from . import site_material_refine as material
from .data import load_normals, read

POLICIES = ("shaft_direction", "equal_cost", "recall_weighted")


def features(m, f):
    # Project residuals along the average color change within the rough outline.
    d = f[m].mean(0)
    amp = np.linalg.norm(d).clip(1)
    proj = f @ (d / amp)
    dist = cv.distanceTransform(m.astype("B"), cv.DIST_L2, 5) - cv.distanceTransform(
        (~m).astype("B"), cv.DIST_L2, 5
    )
    x = [dist.clip(-20, 20) / 10, dist * 0 + np.log(amp) / 3]
    for q in (3, 9, 19, 33):
        p = cv.blur(proj, (q, q))
        z = np.maximum(cv.blur(proj**2, (q, q)) - p**2, 0) ** 0.5
        x.extend([p / amp, z / amp, p / 10, z / 10])
    return np.stack(x, -1).clip(-4, 4).astype("f")


def simulate(bank, rng):
    # Warp the true insert and its noisy prompt independently.
    n = 96
    y, x = rng.integers(np.array(bank.shape[1:3]) - n)
    f = bank[rng.integers(len(bank)), y : y + n, x : x + n]
    t = np.zeros((n, n), "B")
    cv.ellipse(
        t,
        (48, 48),
        (int(rng.integers(16, 65)), int(rng.integers(4, 32))),
        rng.uniform(0, 180),
        0,
        360,
        1,
        -1,
    )
    grid = np.indices(t.shape, dtype="f")[::-1].transpose(1, 2, 0)

    def noise(q):
        return cv.resize(
            rng.standard_normal((q, q, 2)).astype("f"),
            (n, n),
            interpolation=cv.INTER_CUBIC,
        )

    t = cv.remap(t, grid + noise(5) * 2, None, cv.INTER_NEAREST)
    m = cv.remap(t, grid + noise(5) * rng.uniform(2, 10), None, cv.INTER_NEAREST)
    b = int(rng.integers(1, 6))
    m = cv.dilate(m, np.ones((b, b), "B")) > 0
    if not m.any():
        m = t.astype(bool)
    d = rng.standard_normal(2).astype("f")
    d /= max(np.linalg.norm(d), 1e-6)
    amp = rng.uniform(2, 30)
    a = cv.GaussianBlur(t.astype("f"), (9, 9), rng.uniform(0.5, 2))
    v = f + a[:, :, None] * amp * d * (1 + noise(9)[:, :, :1] * rng.uniform(0.2, 0.95))
    j = rng.integers(n * n, size=256)
    return features(m, v).reshape(-1, 18)[j], t.flatten()[j]


@torch.random.fork_rng(devices=[])
def learn(bank, seed):
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    net = nn.Sequential(
        nn.Linear(18, 32), nn.SiLU(), nn.Linear(32, 16), nn.SiLU(), nn.Linear(16, 1)
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.004)
    x, y = [
        torch.from_numpy(np.concatenate(z)).float()
        for z in zip(*(simulate(bank, rng) for _ in range(1200)))
    ]
    for _ in range(1300):
        j = torch.randint(len(x), (1024,))
        loss = F.binary_cross_entropy_with_logits(net(x[j]).flatten(), y[j])
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval()


@torch.no_grad()
def probability(m, f, net):
    return net(torch.from_numpy(features(m, f))).squeeze(-1).sigmoid().numpy()


def connected(m, p, k=0.5, h=7):
    v = p > k
    _, labels = cv.connectedComponents(v.astype("B"))
    out = np.isin(labels, np.unique(labels[v & m]))
    return cv.morphologyEx(out.astype("B"), cv.MORPH_CLOSE, np.ones((h, h), "B")) > 0


def predict(mask, field, net):
    if not mask.any():
        return None, None
    # Keep enough context for all pooling windows and for signed distance.
    x, y, w, h = cv.boundingRect(mask.astype("B"))
    region = np.s_[max(0, y - 35) : y + h + 35, max(0, x - 35) : x + w + 35]
    local = mask[region]
    prob = probability(local, field[region], net)

    def outline(cut):
        selected = connected(local, prob, cut)
        if not selected.any():
            return None
        result = np.zeros_like(mask)
        result[region] = selected
        return result

    return outline(0.5), outline(0.35)


def inspect(root, paths, areas, cache, seed, *, refined=None):
    candidates = {i: entry for i, entry in cache.items() if entry[0].sum() == areas[i]}
    if not candidates:
        return
    model = next(iter(candidates.values()))[1]
    train = load_normals(root / "train/good")
    if not len(train) or min(train[0].shape[:2]) <= 96:
        return
    bank = np.stack([material.differences(im, model)[1] for im in train[::6]])
    net = learn(bank, seed)
    for i, path in enumerate(paths):
        if i not in candidates:
            yield None, None
        else:
            result = predict(
                candidates[i][0], material.differences(read(path), model)[1], net
            )
            if refined is not None and result[-1] is not None:
                refined[i] = result[-1]
            yield result

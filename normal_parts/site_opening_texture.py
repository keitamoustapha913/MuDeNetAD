"""Extend exposed regions along unexpectedly rough edges learned from healthy photos."""

import cv2 as cv
import numpy as np
import torch
from torch import nn

from . import site_exterior_patch as exposure
from .data import load_normals, read

POLICIES = ("bilateral_bend", "fine_texture", "unexpected_texture")
CONTEXT = [1, 2, 3, 4, 6]
DETAIL = [0, 5]


def texture(im):
    g = exposure.gray(im).astype("f")
    a = abs(g - cv.blur(g, (3, 3)))
    b = abs(g - cv.blur(g, (11, 11)))
    return cv.blur(a, (5, 5)), cv.blur(b, (5, 5)), cv.blur(g, (5, 5))


def features(im):
    g = exposure.gray(im).astype("f")
    a, b, l = texture(im)
    x, y = cv.Sobel(g, -1, 1, 0), cv.Sobel(g, -1, 0, 1)
    u, v, w = [cv.blur(t, (7, 7)) for t in (x * x, y * y, x * y)]
    anis = np.hypot(u - v, 2 * w) / (u + v + 1)
    t = np.ptp(im.astype("f"), axis=2)
    return np.dstack(
        (
            a,
            b,
            l,
            anis,
            cv.blur(t, (5, 5)),
            cv.blur(abs(cv.Laplacian(g, -1)), (5, 5)),
            cv.blur(l, (13, 13)),
        )
    )


@torch.random.fork_rng(devices=[])
def fit(ims, seed):
    rng = np.random.default_rng(seed)
    x = torch.from_numpy(
        np.concatenate(
            [
                features(im)[
                    tuple(
                        rng.integers(
                            [[0], [0]], np.array(im.shape[:2])[:, None], size=(2, 1024)
                        )
                    )
                ]
                for im in ims[::3]
            ]
        )
    )
    mu = x.mean(0)
    sd = x.std(0).clip(0.01)
    x = (x - mu) / sd
    torch.manual_seed(seed)
    net = nn.Sequential(
        nn.Linear(5, 32), nn.SiLU(), nn.Linear(32, 16), nn.SiLU(), nn.Linear(16, 2)
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.004)
    for _ in range(1200):
        a = x[torch.randint(len(x), (1024,))]
        pred = net(a[:, CONTEXT])
        loss = (pred - a[:, DETAIL]).abs().mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval(), mu, sd


@torch.no_grad()
def residual(values, model):
    net, mu, sd = model
    a = (torch.from_numpy(values) - mu) / sd
    return (a[..., DETAIL] - net(a[..., CONTEXT])).mean(-1).numpy()


def limits(val, model):
    samples = np.concatenate([features(im)[::8, ::8].reshape(-1, 7) for im in val])
    light = np.concatenate([exposure.gray(im)[::8, ::8].flatten() for im in val])
    return (
        np.percentile(residual(samples, model), 95),
        np.percentile(samples[:, 0], 85),
        np.percentile(light, 95),
    )


def extend(mask, active, reach):
    dist = cv.distanceTransform((~mask).astype("B"), cv.DIST_L2, 5)
    connected = (active & (dist < reach)) | mask
    joined = cv.morphologyEx(
        connected.astype("B"), cv.MORPH_CLOSE, np.ones((5, 5), "B")
    )
    _, labels = cv.connectedComponents(joined)
    return np.isin(labels, np.unique(labels[mask]))


def predict(image, mask, model, thresholds, reach):
    values = features(image)
    unexpected, fine, bright = thresholds
    # Avoid extending a tear onto an adjacent reflective component.
    nearby = cv.dilate(values[:, :, 2], np.ones((9, 9), "B"))
    active = (values[:, :, 0] > fine) & (nearby < bright)
    return extend(mask, active, reach), extend(
        mask, active & (residual(values, model) > unexpected), reach
    )


def capture(options, openings):
    for i, (plain, learned) in enumerate(options):
        if learned is not None and learned.any():
            openings[i] = learned
        yield plain, learned


def inspect(root, paths, areas, openings, reach, seed):
    candidates = {i: m for i, m in openings.items() if m.sum() == areas[i]}
    if not candidates:
        return
    model = fit(load_normals(root / "train/good"), seed)
    thresholds = limits(load_normals(root / "validation/good"), model)
    for i, path in enumerate(paths):
        if i not in candidates:
            yield None, None
        else:
            yield predict(read(path), candidates[i], model, thresholds, reach)

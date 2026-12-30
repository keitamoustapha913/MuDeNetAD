"""Learn exposed background from the inside and outside of healthy enclosures."""

import cv2 as cv
import numpy as np
import torch
from torch import nn

from . import data, site_enclosure

POLICIES = ("registered_parts", "dark_patch", "background_network")


def depth(image):
    frame = site_enclosure.frame(image)
    if frame is None:
        return None
    origin, axes, size = frame
    y, x = np.indices(image.shape[:2], dtype="f")
    d = np.stack([a * (x - origin[0]) + b * (y - origin[1]) for a, b in axes])
    return np.minimum(d, size[:, None, None] - d).min(0)


def gray(image):
    return cv.cvtColor(image, cv.COLOR_BGR2GRAY)


def features(image):
    x = cv.blur(image.astype("f"), (5, 5))[::3, ::3]
    g = gray(image).astype("f")
    texture = cv.blur(abs(g - cv.blur(g, (5, 5))), (5, 5))[::3, ::3]
    return np.stack(
        [
            (x.mean(2) - 30) / 10,
            (x[:, :, 0] - x[:, :, 1]) / 3,
            (x[:, :, 1] - x[:, :, 2]) / 3,
            texture / 3,
        ],
        -1,
    )


@torch.random.fork_rng(devices=[])
def train(images, seed):
    rng = np.random.default_rng(seed)
    examples = []
    for image in images:
        d = depth(image)
        if d is None:
            continue
        d = d[::3, ::3]
        inside, outside = d > 20, d < -10
        if not inside.any() or not outside.any():
            continue
        f = features(image)
        for mask in (inside, outside):
            region = f[mask]
            examples.append(region[rng.integers(len(region), size=200)])
    if not examples:
        return None
    x = torch.tensor(np.concatenate(examples))
    y = torch.arange(len(examples)).remainder(2).float().repeat_interleave(200)
    torch.manual_seed(seed)
    net = nn.Sequential(
        nn.Linear(4, 16), nn.SiLU(), nn.Linear(16, 16), nn.SiLU(), nn.Linear(16, 1)
    )
    optimizer = torch.optim.Adam(net.parameters(), lr=0.01)
    for _ in range(500):
        ix = torch.randint(len(y), (1024,))
        loss = nn.functional.binary_cross_entropy_with_logits(
            net(x[ix]).flatten(), y[ix]
        )
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return net.eval()


def darkness(image, d):
    # Exclude a band where imprecise registration can expose the exterior.
    return cv.blur(np.where(d > 15, 255.0 - gray(image), 0).astype("f"), (9, 9))


def fit(root, seed):
    net = train((data.read(p) for p in sorted(root.glob("train/good/*.png"))), seed)
    if net is None:
        return None
    limits = []
    for path in sorted(root.glob("validation/good/*.png")):
        image = data.read(path)
        d = depth(image)
        if d is not None:
            limits.append(darkness(image, d.astype("i2")).max())
    return (net, max(limits)) if limits else None


def outline(background, d, seeds):
    # Remove thin bridges to the outer border before growing the selected patch.
    core = cv.morphologyEx(
        (background & (d > 7)).astype("B"),
        cv.MORPH_OPEN,
        cv.getStructuringElement(cv.MORPH_ELLIPSE, (7, 7)),
    )
    _, labels = cv.connectedComponents(core)
    selected = np.unique(labels[seeds])
    selected = selected[selected > 0]
    if not len(selected):
        return None
    region = np.isin(labels, selected).astype("B")
    return (
        cv.dilate(region, cv.getStructuringElement(cv.MORPH_ELLIPSE, (11, 11))) > 0
    ) & (d > 0)


@torch.no_grad()
def predict(model, image):
    net, limit = model
    d = depth(image)
    if d is None:
        return None, None
    d = d.astype("i2")
    peaks = darkness(image, d) > limit
    if not peaks.any():
        return None, None
    seeds = cv.dilate(peaks.astype("B"), np.ones((9, 9), "B")) > 0
    p = net(torch.tensor(features(image))).squeeze(-1).sigmoid().numpy()
    background = cv.resize(p, image.shape[1::-1]) > 0.5
    return outline(gray(image) < 255 - limit, d, seeds), outline(background, d, seeds)


def inspect(root, paths, seed):
    model = fit(root, seed)
    if model is not None:
        return (predict(model, data.read(path)) for path in paths)

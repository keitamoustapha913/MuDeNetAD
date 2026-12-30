"""Learn the radial appearance of simulated dark spots on repeated items."""

import cv2 as cv
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from . import site_item_injury as injury
from . import site_item_tone as tone

POLICIES = ("material boundary", "contrast", "radial classifier", "learned outline")
RADII = (3, 6, 9, 12)
ANGLES = np.arange(24) * np.pi / 12
UNIT = np.stack([np.cos(ANGLES), np.sin(ANGLES)], -1).astype("f")
OFFSETS = np.arange(0, 3.1, 0.25, dtype="f")[:, None, None] * UNIT


def candidates(crop):
    gray = cv.cvtColor(crop, cv.COLOR_BGR2GRAY).astype("f")
    inside = np.hypot(*np.indices(gray.shape) - 47.5) < 37
    peaks = []
    for r in RADII:
        response = cv.GaussianBlur(gray, (0, 0), r * 1.6) - cv.GaussianBlur(
            gray, (0, 0), r / 2
        )
        maximum = cv.dilate(response, np.ones((r * 2 + 1,) * 2, "B"))
        y, x = np.where((response == maximum) & inside)
        peaks.extend((response[a, b], a, b, r) for a, b in zip(y, x, strict=True))
    return sorted(peaks, reverse=True)[:5]


def rings(crop, y, x, r):
    coords = np.array([x, y], "f") + OFFSETS * int(r)
    return cv.remap(
        crop, coords, None, cv.INTER_LINEAR, borderMode=cv.BORDER_REFLECT
    ).astype("f")


def random_sites(bank):
    rng = np.random.default_rng(42)
    raw = []
    for im in bank:
        angles = rng.uniform(0, 2 * np.pi, 8)
        d = 37 * np.sqrt(rng.random(8))
        for y, x, r in zip(
            47.5 + d * np.sin(angles),
            47.5 + d * np.cos(angles),
            rng.choice(RADII, 8),
            strict=True,
        ):
            raw.append(rings(im, y, x, r))
    return np.stack(raw)


def describe(a):
    variation = np.abs(a - np.roll(a, 1, 2)).mean(2)
    return np.concatenate([a.mean(2), a.std(2), variation], 2)[:, 1::2].reshape(
        len(a), -1
    )


@torch.random.fork_rng(devices=[])
def scores(raw, n, sites, seed):
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    x = describe(raw)
    mu = x[:n].mean(0)
    sd = x[:n].std(0).clip(1)
    tx = torch.from_numpy((x - mu) / sd)
    net = nn.Sequential(
        nn.Linear(x.shape[1], 48),
        nn.SiLU(),
        nn.Linear(48, 24),
        nn.SiLU(),
        nn.Linear(24, 1),
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.004)
    distance = np.arange(13)[None, :, None, None] / 4
    for _ in range(250):
        orig = sites[rng.integers(len(sites), size=128)]
        width = rng.uniform(0.65, 1.8, (128, 1, 1, 1))
        blur = rng.uniform(0.08, 0.38, (128, 1, 1, 1))
        opacity = (1 / (1 + np.exp((distance - width) / blur))).astype("f")
        dark = orig * (1 - opacity * rng.uniform(0.3, 0.85, (128, 1, 1, 1)).astype("f"))
        synth = torch.from_numpy((describe(dark) - mu) / sd)
        loss = (
            F.softplus(-net(synth)).mean()
            + F.softplus(net(tx[torch.randint(n, (128,))])).mean()
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net(tx).detach().numpy().ravel()


def outline(crop, y, x, r):
    light = cv.cvtColor(crop, cv.COLOR_BGR2GRAY).astype("f")
    d = np.hypot(*np.indices(light.shape) - np.array([y, x])[:, None, None])
    level = (light[y, x] + np.median(light[(d >= 2 * r) & (d <= 3 * r)])) / 2
    if light[y, x] >= level:
        return None
    _, labels = cv.connectedComponents(((d <= 2 * r) & (light < level)).astype("B"))
    return labels == labels[y, x]


def encode(rays):
    """Measure each color relative to the center and normalize for illumination."""
    return ((rays - rays[:, :1]) / (rays.mean(1, keepdim=True) + 0.05)).flatten(1)


@torch.random.fork_rng(devices=[])
def fit_boundary(sites, seed):
    """Sample soft edges and supervise the known interior along each ray."""
    torch.manual_seed(seed)
    net = nn.Sequential(
        nn.Linear(39, 64), nn.SiLU(), nn.Linear(64, 32), nn.SiLU(), nn.Linear(32, 13)
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.004)
    bank = torch.from_numpy(sites.transpose(0, 2, 1, 3).reshape(-1, 13, 3)) / 128
    distance = torch.arange(13) / 4
    for _ in range(400):
        orig = bank[torch.randint(len(bank), (512,))]
        width = torch.empty(512, 1).uniform_(0.5, 2.5)
        blur = torch.empty(512, 1).uniform_(0.08, 0.38)
        opacity = ((width - distance) / blur).sigmoid()
        dark = orig * (1 - opacity * torch.empty(512, 1).uniform_(0.3, 0.85)).unsqueeze(
            -1
        )
        loss = F.binary_cross_entropy_with_logits(
            net(encode(dark)), (opacity > 0.5).float()
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval()


@torch.no_grad()
def learned_outline(net, sample, y, x, r):
    rays = torch.from_numpy(sample.transpose(1, 0, 2)) / 128
    p = net(encode(rays)).sigmoid().numpy()
    dy, dx = (
        np.indices((injury.SIDE,) * 2, dtype="f") - np.array([y, x], "f")[:, None, None]
    )
    d = np.hypot(dy, dx) / float(r)
    angle = np.arctan2(dy, dx) * len(ANGLES) / (2 * np.pi)
    # Wrap across the angular seam only. Exclude pixels beyond the last radius.
    pred = cv.remap(p, d * 4, angle, cv.INTER_LINEAR, borderMode=cv.BORDER_WRAP)
    return (pred > 0.5) & (d < 3)


def review(bank, held, selected, radius, shape, seed):
    # Interpolating a small item invents texture between native samples.
    if 2 * radius < injury.SIDE:
        return
    items = bank.shape[1]
    crops = np.concatenate(
        [bank, np.stack(held), np.stack([v[1] for v in selected.values()])]
    ).reshape(-1, 96, 96, 3)
    records = [(i, *c) for i, im in enumerate(crops) for c in candidates(im)]
    n = sum(i < len(bank) * items for i, *_ in records)
    h = sum(i < (len(bank) + len(held)) * items for i, *_ in records)
    if not n or n == h:
        return
    raw = np.stack([rings(crops[i], y, x, r) for i, _, y, x, r in records])
    sites = random_sites(crops[: len(bank) * items])
    logits = scores(raw, n, sites, seed)
    boundary = None
    keys = list(selected)
    for j, z in enumerate((np.array([row[1] for row in records]), logits)):
        limit = z[:h].max()
        for k in np.flatnonzero(z[h:] > limit) + h:
            i, _, y, x, r = records[k]
            key = keys[i // items - len(bank) - len(held)]
            center = selected[key][0][i % items]
            if j == 1:
                if boundary is None:
                    boundary = fit_boundary(sites, seed)
                learned = learned_outline(boundary, raw[k], y, x, r)
                yield key, 2, injury.project(learned, center, radius, shape)
            mask = outline(crops[i], y, x, r)
            if mask is not None:
                yield (
                    key,
                    j,
                    injury.project(mask, center, radius, shape),
                )


def inspect(root, paths, areas, seed):
    def extract(im, pts, radius):
        return injury.crops(im, pts, radius, spare=False)

    changes = {}
    for samples in tone.samples(root, paths, areas, extract):
        for i, j, mask in review(*samples, seed):
            changes[i, j] = changes.get((i, j), False) | mask
    for i in range(len(paths)):
        yield tuple(changes.get((i, j)) for j in range(len(POLICIES) - 1))

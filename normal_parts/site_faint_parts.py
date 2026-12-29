"""Learn the footprint of faint parts from aligned healthy component crops."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch
from torch import nn

from . import extent_dense, extent_sets


def gray(image):
    return cv.cvtColor(image, cv.COLOR_BGR2GRAY)


def donors(images):
    """Align the shorter of two recurrent lengths, starting at its wide end."""
    sizes = extent_sets.modes([extent_sets.proposals(im) for im in images[::3]])
    if len(sizes) != 2:
        return None
    pieces = []
    y, x = np.mgrid[-32:32, -12:116].astype("f")
    for image in images:
        pairs = extent_dense.teachers(image, sizes)
        if pairs is None:
            continue
        a, b = pairs[0]
        along = (b - a) / np.linalg.norm(b - a)
        across = np.array([-along[1], along[0]])
        grid = (a + x[..., None] * along + y[..., None] * across).astype("f")
        pieces.append(cv.remap(gray(image), grid, None, cv.INTER_LINEAR))
    return np.stack(pieces) if len(pieces) >= 12 else None


def locations(images):
    """Estimate where reflective components recur in the training photos."""
    freq = cv.blur(
        (np.stack([gray(im)[::4, ::4] for im in images]) > 145).mean(0), (9, 9)
    )
    n, labels, stats, _ = cv.connectedComponentsWithStats(np.uint8(freq > 0.04))
    if n < 2:
        return None
    region = labels == 1 + stats[1:, 4].argmax()
    centers = np.column_stack(np.where(region)) * 4
    inside = ((centers >= 48) & (centers <= np.array(images[0].shape[:2]) - 48)).all(1)
    if not inside.any():
        return None
    return centers[inside], region, freq


def support(images):
    location = locations(images)
    if location is None:
        return None
    centers, region, freq = location
    return centers, region & (freq >= np.percentile(freq[region], 75))


def features(g):
    g = g.astype("f")
    z = g - cv.GaussianBlur(g, (9, 9), 1.8)
    return np.stack((g / 80 - 1, z / np.sqrt(3 + cv.blur(z * z, (11, 11))), z / 15))


def examples(images, pieces, pattern, centers, seed, n=2400):
    """Blend actual texture and a median silhouette into half the crops."""
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[-48:48, -48:48].astype("f")
    result = []
    for k in range(n):
        i = rng.integers(len(images))
        v, u = centers[rng.integers(len(centers))] - 48
        dest = gray(images[i][v : v + 96, u : u + 96])
        m = np.zeros_like(dest)
        if k % 2:
            a = rng.uniform(-np.pi, np.pi)
            b, c = rng.uniform(-22, 22, 2)
            along = ((x - b) * np.cos(a) + (y - c) * np.sin(a)) / rng.uniform(
                0.55, 1.3
            ) + 66
            across = ((y - c) * np.cos(a) - (x - b) * np.sin(a)) / rng.uniform(
                0.65, 1.35
            ) + 32
            grid = np.stack((along, across), -1).astype("f")
            m = cv.remap(pattern, grid, None, cv.INTER_NEAREST)
            source = cv.remap(
                pieces[rng.integers(len(pieces))], grid, None, cv.INTER_LINEAR
            ).astype("f")
            texture = source - cv.GaussianBlur(source, (11, 11), 2)
            patch = (
                (source - 140) * rng.uniform(0.02, 0.35)
                + rng.uniform(26, 94)
                + texture * rng.uniform(0, 0.55)
            )
            alpha = cv.GaussianBlur(m.astype("f"), (5, 5), 1) * rng.uniform(0.45, 1)
            dest = np.clip(dest * (1 - alpha) + patch * alpha, 0, 255).astype("B")
        result.append((features(dest), m.astype("f")))
    return [torch.tensor(np.stack(col)) for col in zip(*result, strict=True)]


@torch.random.fork_rng(devices=[])
def train(data, seed, steps=950):
    torch.manual_seed(seed)
    x, y = data
    net = nn.Sequential(
        nn.Conv2d(x.shape[1], 12, 5, 2, 2),
        nn.SiLU(),
        nn.Conv2d(12, 16, 3, 2, 1),
        nn.SiLU(),
        nn.Conv2d(16, 24, 3, padding=1),
        nn.SiLU(),
        nn.Conv2d(24, 24, 3, padding=2, dilation=2),
        nn.SiLU(),
        nn.Conv2d(24, 16, 3, padding=2, dilation=2),
        nn.SiLU(),
        nn.Conv2d(16, 1, 1),
    ).to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(net.parameters(), lr=0.004)
    for _ in range(steps):
        idx = torch.randint(len(x), (16,))
        z = net(x[idx].contiguous(memory_format=torch.channels_last))[:, 0]
        loss = nn.functional.binary_cross_entropy_with_logits(
            z, y[idx, ::4, ::4], pos_weight=torch.tensor(3.0)
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval()


@torch.no_grad()
def score(net, image):
    return reflect(net, features(gray(image)))


@torch.no_grad()
def reflect(net, channels):
    a = torch.from_numpy(channels)
    views = [(), (-2,), (-1,), (-2, -1)]
    b = net(
        torch.stack([a.flip(d) for d in views]).contiguous(
            memory_format=torch.channels_last
        )
    )[:, 0]
    return (
        torch.stack([v.flip(d) for v, d in zip(b, views, strict=True)]).mean(0).numpy()
    )


def peak(z, core):
    response = cv.blur(z.clip(0), (7, 7)) * core
    y, x = np.unravel_index(response.argmax(), response.shape)
    return response[y, x], x, y


@dataclass
class Model:
    net: nn.Module
    core: np.ndarray
    area: int
    light: float
    limit: float


def fit(images, validation, seeds=(42, 7)):
    if not len(images) or not len(validation):
        return None
    location = support(images)
    if location is None:
        return None
    centers, core = location
    pieces = donors(images)
    if pieces is None:
        return None
    light, pattern = cv.threshold(
        np.median(pieces, 0).astype("B"), 0, 1, cv.THRESH_OTSU
    )
    if not pattern.any():
        return None
    models = []
    for seed in seeds:
        net = train(examples(images, pieces, pattern, centers, seed), seed)
        limit = max(peak(score(net, im), core)[0] for im in validation)
        models.append(Model(net, core, int(pattern.sum()), light, 1.25 * limit))
    return models


def component(z, x, y, shape, threshold):
    _, labels = cv.connectedComponents(np.uint8(z > threshold))
    near = labels[max(0, y - 3) : y + 4, max(0, x - 3) : x + 4]
    if not near.any():
        return None
    k = np.bincount(near[near > 0]).argmax()
    return cv.resize((labels == k).astype("f"), shape[::-1]) > 0.5


def propose(model, image, previous_area):
    # Protect small localized warnings and broad inventory decisions.
    if previous_area and not model.area <= previous_area <= 2 * model.area:
        return None
    z = score(model.net, image)
    value, x, y = peak(z, model.core)
    if value <= model.limit:
        return None
    mask = component(z, x, y, image.shape[:2], 0)
    if mask is None or not model.area / 4 < mask.sum() < 2 * model.area:
        return None
    if (
        mask.sum() < previous_area / 3
        or np.percentile(gray(image)[mask], 90) > model.light
    ):
        return None
    width, length = sorted(
        cv.minAreaRect(np.column_stack(np.where(mask)).astype("f"))[1]
    )
    if length <= 2 * width:
        return mask
    # A small core can be just the shaft, with a much fainter attachment.
    small = mask.sum() < model.area
    grown = component(z, x, y, mask.shape, -2 if small else -1)
    near = cv.distanceTransform(np.uint8(~mask), cv.DIST_L2, 5) < (24 if small else 10)
    return mask | (grown & near)

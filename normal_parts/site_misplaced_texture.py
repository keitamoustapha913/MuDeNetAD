"""Learn which compartment supplied a local texture and locate misplaced material."""

import cv2 as cv
import numpy as np
import torch
from torch import nn

from . import site_interior_memory as interior
from . import site_part_inventory as inventory
from .site_patch_location import resize


def texture(image):
    gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY).astype("f")
    residual = np.stack(
        [cv.absdiff(gray, cv.blur(gray, (n, n))) for n in (3, 7, 17)], -1
    )
    return np.concatenate([cv.blur(residual, (n, n))[::2, ::2] for n in (5, 13)], -1)


@torch.random.fork_rng(devices=[])
def fit(train, cells, seed, steps=500):
    cores = np.stack([cv.erode(m.astype("B"), np.ones((7, 7), "B")) > 0 for m in cells])
    if not cores.any((1, 2)).all():
        return None
    active = cores.any(0)
    x = torch.from_numpy(np.stack([texture(im)[::4, ::4][active] for im in train[::3]]))
    y = torch.from_numpy(cores[:, active].argmax(0))
    mean = x.mean((0, 1))
    std = x.std((0, 1)).clamp_min(0.01)
    x = (x - mean) / std
    torch.manual_seed(seed)
    net = nn.Sequential(
        nn.Linear(x.shape[-1], 32),
        nn.SiLU(),
        nn.Linear(32, 16),
        nn.SiLU(),
        nn.Linear(16, len(cores)),
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.005)
    for _ in range(steps):
        ids = torch.randint(x.shape[1], (1024,))
        p = net(x[torch.randint(len(x), (1024,)), ids])
        loss = nn.functional.cross_entropy(p, y[ids])
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval(), mean, std


@torch.no_grad()
def predict(model, x):
    net, mean, std = model
    return net((torch.from_numpy(x) - mean) / std).softmax(-1).numpy()


def peaks(probs, cells):
    scores = []
    for k, reg in enumerate(cells):
        other = np.delete(probs, k, axis=2).max(2) * reg
        scores.append([cv.blur(other, (w, w)).max() for w in (7, 11)])
    return np.array(scores)


def outline(field, cell):
    smoothed = cv.blur(field, (11, 11)) * cell
    signal = cv.blur(smoothed, (21, 21))
    peak = np.unravel_index(signal.argmax(), signal.shape)
    _, cc = cv.connectedComponents((smoothed > 0.6).astype("B"))
    if not cc[peak]:
        return None
    return cc == cc[peak]


def eligible(prior, regions, source, destination):
    """Keep local warnings and complete exchanges intact."""
    if not prior.any():
        return True
    if prior.shape != source.shape or np.array_equal(prior, source | destination):
        return False
    return any(
        np.array_equal(prior, region) or np.array_equal(prior, region | destination)
        for region in regions
        if (region & source).any() and not (region & ~source).any()
    )


def between_items(image, mask, cell, params):
    if params is None:
        return True
    count, radius = params
    small = cv.resize(image, cell.shape[::-1], interpolation=cv.INTER_AREA)
    centers = interior.centers(small, cell, count, radius)
    if centers is None:
        return False
    xy = (
        np.column_stack(np.where(mask))[:, ::-1]
        * np.array(cell.shape[::-1])
        / np.array(mask.shape[::-1])
    )
    distance = np.linalg.norm(
        xy[:, None] - np.asarray(centers)[None, :, :2], axis=2
    ).min(1)
    return np.median(distance) > radius


def review(images, group, base, cells, regions, prior, seed):
    train, val, test = images
    if len(cells) < 2:
        return {}
    model = fit(train, cells, seed)
    if model is None:
        return {}
    fine = resize(cells, texture(train[0]).shape[:2])

    def measure(x):
        return peaks(predict(model, x[::2, ::2]), fine[:, ::2, ::2])

    limit = np.maximum.reduce(
        [measure(texture(im)) for batch in (train, val) for im in batch]
    )
    points = np.stack([inventory.peaks(im, group) for im in train])
    params = [inventory.scale(points, cell) for cell in base]
    changes = {}
    for i, im in enumerate(test):
        x = texture(im)
        targets = np.flatnonzero((measure(x) > limit).all(1))
        if len(targets) != 1:
            continue
        target = targets[0]
        probs = predict(model, x)
        sources = np.arange(len(cells)) != target
        mask = outline(probs[..., sources].max(2), fine[target])
        if mask is None:
            continue
        scores = probs[mask].mean(0)
        scores[target] = -1
        source = cells[scores.argmax()]
        if eligible(prior[i], regions, source, cells[target]) and between_items(
            im, mask, base[target], params[target]
        ):
            changes[i] = mask
    return changes

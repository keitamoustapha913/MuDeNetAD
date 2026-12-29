"""Learn the extent of each repeated position and narrow whole-region alarms."""

import cv2 as cv
import numpy as np
import torch
from torch import nn

from . import site_interior_memory as interior
from . import site_part_inventory as inventory
from .site_set_completion import planes


def ordered_centers(train, cell, count, radius):
    axis = np.ptp(np.column_stack(np.where(cell))[:, ::-1], axis=0).argmax()
    rows = []
    for im in train:
        small = cv.resize(im, cell.shape[::-1], interpolation=cv.INTER_AREA)
        points = interior.centers(small, cell, count, radius)
        if not points:
            return None
        rows.append(np.asarray(sorted(points, key=lambda p: p[axis]))[:, :2])
    return np.stack(rows)


def support(centers, radius, shape):
    """Include places covered by recurring items even when the item moves."""
    counts = np.zeros(shape, "f")
    for row in centers:
        mask = np.zeros(shape, "B")
        for x, y in row:
            cv.circle(mask, (round(x), round(y)), radius, 1, -1)
        counts += mask
    return counts > 0.05 * len(centers)


def samples(area, centers, foreground):
    y, x = np.where(area)
    loc = np.stack([x, y], 1).astype("f")
    labels = []
    for row, mask in zip(centers, foreground, strict=True):
        keep = mask[y, x]
        distance = np.linalg.norm(loc[keep, None] - row, axis=-1)
        labels.append(np.column_stack([np.flatnonzero(keep), np.argmin(distance, 1)]))
    return (loc - loc.mean(0)) / loc.std(0).clip(1), np.concatenate(labels)


@torch.random.fork_rng(devices=[])
def fit(loc, labels, seed, count, steps=400):
    torch.manual_seed(seed)
    x = torch.tensor(loc)
    labels = torch.tensor(labels)
    net = nn.Sequential(
        nn.Linear(2, 32), nn.SiLU(), nn.Linear(32, 32), nn.SiLU(), nn.Linear(32, count)
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.01)
    for _ in range(steps):
        ids, target = labels[torch.randint(len(labels), (1024,))].T
        loss = nn.functional.cross_entropy(net(x[ids]), target)
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        return net(x).softmax(1).numpy()


def propose(prob, area, foreground, eligible):
    label = prob.argmax(1)
    count = prob.shape[1]
    if np.unique(label).size != count:
        return {}

    def coverage(batch):
        values = batch[:, area]
        return np.stack([values[:, label == j].mean(1) for j in range(count)], 1)

    train, val, test = map(coverage, foreground)
    floor = np.minimum(train.min(0), val.min(0))
    if (floor <= 0).any():
        return {}
    missing = test < floor
    changes = {}
    for i in np.flatnonzero(eligible & missing.any(1) & ~missing.all(1)):
        mask = np.zeros_like(area)
        mask[area] = prob[:, missing[i]].sum(1) > 0.5
        if mask.any():
            changes[i] = mask
    return changes


def review(images, group, base, cells, prior, seed):
    train = images[0]
    points = np.stack([inventory.peaks(im, group) for im in train])
    changes = {}
    for cell, parent in zip(base, cells, strict=True):
        params = inventory.scale(points, cell)
        if params is None:
            continue
        eligible = np.array([np.array_equal(mask, parent) for mask in prior])
        if not eligible.any():
            continue
        count, radius = params
        centers = ordered_centers(train, cell, count, radius)
        if centers is None:
            continue
        area = support(centers, radius, cell.shape)
        fields = [
            np.stack([planes(im)[1][group.channel] for im in batch]) for batch in images
        ]
        threshold = cv.threshold(fields[0][:, cell], 0, 255, cv.THRESH_OTSU)[0]
        foreground = [(field > threshold) == group.bright for field in fields]
        loc, labels = samples(area, centers, foreground[0])
        if not len(labels) or np.unique(labels[:, 1]).size != count:
            continue
        prob = fit(loc, labels, seed, count)
        changes.update(propose(prob, area, foreground, eligible))
    return changes

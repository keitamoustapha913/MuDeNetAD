"""Learn consistent mixtures from complete groups of unlabeled object crops."""

import cv2 as cv
import numpy as np
import torch
from torch import nn

from . import site_interior_memory as interior
from . import site_item_vacancy as vacancy
from . import site_part_inventory as inventory
from .site_patch_location import resize


def observe(image, cell, count, radius):
    small = cv.resize(image, cell.shape[::-1], interpolation=cv.INTER_AREA)
    pts = interior.centers(small, cell, count, radius)
    if not pts:
        return None
    ratio = np.array(image.shape[1::-1]) / cell.shape[::-1]
    side = max(2, 2 * round(0.85 * radius * ratio.mean()))
    crops = []
    for x, y, _ in pts:
        center = tuple(((np.array([x, y]) + 0.5) * ratio - 0.5).astype("f"))
        patch = cv.getRectSubPix(image, (side, side), center)
        crops.append(cv.resize(patch, (48, 48), interpolation=cv.INTER_AREA))
    return np.stack(crops), np.array(pts)


def encode(patches):
    return torch.tensor(patches.transpose(0, 1, 4, 2, 3)).float() / 64 - 1.5


@torch.random.fork_rng(devices=[])
def fit(patches, seed, steps=400):
    """Reward consistent counts and confident assignments using both classes."""
    torch.manual_seed(seed)
    x = encode(patches)
    net = nn.Sequential(
        nn.Conv2d(3, 12, 5, 2, 2),
        nn.SiLU(),
        nn.Conv2d(12, 16, 3, 2, 1),
        nn.SiLU(),
        nn.Conv2d(16, 24, 3, 2, 1),
        nn.SiLU(),
        nn.AdaptiveMaxPool2d(1),
        nn.Flatten(),
        nn.Linear(24, 1),
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.004)
    for _ in range(steps):
        a = x[torch.randint(len(x), (32,))].flatten(0, 1)
        if torch.rand(()) > 0.5:
            a = a.flip(-2)
        a = torch.rot90(a, int(torch.randint(4, ())), (-2, -1))
        a = a + torch.randn(len(a), 1, 1, 1) * 0.08
        p = net(a).reshape(-1, x.shape[1]).sigmoid()
        loss = p.sum(1).var() + (p * (1 - p)).mean() + 2 * (p.mean() - 0.5) ** 2
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval()


@torch.no_grad()
def scores(net, patches):
    return torch.cat(
        [
            net(a.flatten(0, 1)).reshape(-1, patches.shape[1])
            for a in encode(patches).split(32)
        ]
    ).numpy()


def surplus(logits, n, stop):
    """Require extra minority members to score like typical healthy members."""
    counts = (logits > 0).sum(1)
    if np.median(counts[:n]) > logits.shape[1] / 2:
        logits = -logits
        counts = (logits > 0).sum(1)
    expected = int(np.median(counts[:n]))
    if (
        not 0 < expected < logits.shape[1] / 2
        or np.mean(counts[n:stop] == expected) < 0.9
    ):
        return {}
    healthy = np.sort(logits[:stop], axis=1)
    limit = max(
        0, healthy[:, -expected - 1].max(), np.percentile(healthy[:, -expected], 10)
    )
    result = {}
    for i, row in enumerate(logits[stop:]):
        selected = row > limit
        if selected.sum() > expected and (row < 0).any():
            result[i] = selected
    return result


def outline(area, centers, selected):
    y, x = np.where(area)
    distance = np.linalg.norm(np.stack([x, y], 1)[:, None] - centers, axis=-1)
    mask = np.zeros_like(area)
    mask[area] = selected[distance.argmin(1)]
    return mask


def review(images, group, cells, regions, prior, seed):
    train, val, _ = images
    if not len(train) or not len(val):
        return {}
    shape = group.regions(train[0])[1].shape
    points = np.stack([inventory.peaks(im, group) for im in train])
    changes = {}
    for parent, cell in zip(cells, resize(cells, shape), strict=True):
        if (regions & parent).any((1, 2)).sum() != 1:
            continue
        params = inventory.scale(points, cell)
        if params is None or params[0] < 3:
            continue
        count, radius = params
        rows = [observe(im, cell, count, radius) for batch in images for im in batch]
        n = len(train)
        stop = n + len(val)
        if any(row is None for row in rows[:stop]):
            continue
        crops = np.stack([row[0] if row is not None else rows[0][0] for row in rows])
        net = fit(crops[:n], seed)
        candidates = surplus(scores(net, crops), n, stop)
        if not candidates:
            continue
        centers = np.stack([row[1][:, :2] for row in rows[:n]]).astype(int)
        area = vacancy.support(centers, radius, shape)
        floor = min(row[1][-1, 2] for row in rows[:stop])
        for i, selected in candidates.items():
            row = rows[stop + i]
            if row is None or row[1][-1, 2] < floor:
                continue
            earlier = resize([prior[i]], shape)[0]
            if earlier.any() and (earlier & area).sum() < 0.8 * max(
                earlier.sum(), area.sum()
            ):
                continue
            changes[i] = outline(area, row[1][:, :2], selected)
    return changes

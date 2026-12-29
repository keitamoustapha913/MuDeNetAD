"""Discover mobile foreground by learning a conserved amount per stable region."""

import cv2 as cv
import numpy as np
import torch
from torch import nn


def layout(group, images, *, recover=False):
    masks = []
    for im in images:
        _, labels, ids = group.regions(im)
        masks.append(np.isin(labels, ids))
    return split_layout(np.mean(masks, 0), group.low, group.count, recover=recover)


def split_layout(frequency, minimum, count, *, recover=False):
    """Raise the occupancy threshold when thin gaps disappear in the mean."""
    for threshold in (0.5, 0.55, 0.6, 0.65, 0.7, 0.75) if recover else (0.5,):
        _, labels, stats, _ = cv.connectedComponentsWithStats(
            np.uint8(frequency > threshold)
        )
        ids = np.flatnonzero(stats[1:, -1] >= minimum) + 1
        if len(ids) == count:
            return np.stack([labels == i for i in ids])
        if len(ids) > count:
            break
    return None


def codes(images):
    def encode(im):
        small = cv.resize(im, (256, 192), interpolation=cv.INTER_AREA)
        b, g, r = (small.astype("i") // 32).transpose(2, 0, 1)
        return b * 64 + g * 8 + r

    return np.stack([encode(im) for im in images])


def statistics(colors, cells):
    n = len(colors)
    inside = colors[:, cells.any(0)].astype("i")
    hist = np.stack(
        [
            np.bincount(
                (colors[:, m] + np.arange(n)[:, None] * 512).ravel(), minlength=n * 512
            ).reshape(n, 512)
            for m in cells
        ],
        axis=1,
    )
    pairs = inside * 512 + np.roll(inside, 1, axis=0)
    joint = np.bincount(pairs.ravel(), minlength=512**2).reshape(512, 512) / pairs.size
    return torch.Tensor(hist), torch.Tensor(joint)


def objective(p, hist, joint):
    """Reward pixel changes while penalizing variation in total area per cell."""
    area = hist @ p
    cv2 = area.var(0, unbiased=False) / (area.mean(0).square() + 1)
    total = joint.sum(1) @ p
    variance = joint.sum(1) @ p.square() - (p * (joint @ p)).sum(0)
    return 4 * cv2.mean(0) - variance / (total + 1e-4)


def fit(stats, seed, steps=250):
    hist, joint = stats
    colors = (
        torch.tensor(np.indices((8, 8, 8)).reshape(3, -1).T, dtype=torch.float32) / 3.5
        - 1
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        net = nn.Sequential(nn.Linear(3, 24), nn.SiLU(), nn.Linear(24, 12))
        opt = torch.optim.AdamW(net.parameters(), lr=0.04)
        for _ in range(steps):
            p = net(colors).sigmoid()
            loss = objective(p, hist, joint)
            opt.zero_grad()
            loss.sum().backward()
            opt.step()
        with torch.no_grad():
            p = net(colors).sigmoid()
            loss = objective(p, hist, joint)
            return p[:, loss.argmin()].numpy(), loss.min().item()


def threshold(stats):
    colors = torch.tensor(np.indices((8, 8, 8)).reshape(3, -1).T, dtype=torch.float32)
    candidates = (colors[:, :, None] > torch.arange(7)).reshape(512, -1).float()
    candidates = torch.cat([candidates, 1 - candidates], 1)
    loss = objective(candidates, *stats)
    return candidates[:, loss.argmin()].numpy()


def areas(colors, cells, p):
    return np.stack([p[colors[:, m]].sum(1) for m in cells], axis=1)


def masks(colors, cells, table, expected, shape):
    amounts = areas(colors, cells, table)
    for im, row in zip(colors, amounts, strict=True):
        flags = np.zeros(im.shape, bool)
        for mask, a, b in zip(cells, row, expected, strict=True):
            if a < 0.5 * b:
                flags |= mask
            elif a > 1.5 * b:
                flags |= mask & (table[im] > 0.5)
        yield (
            cv.resize(flags.astype("B"), shape[::-1], interpolation=cv.INTER_NEAREST)
            > 0
        )


def evaluate(
    images,
    group,
    *,
    surfaces=False,
    extensions=False,
    reconstruction=False,
    identity=False,
    direction=False,
    centerline=False,
):
    direction = direction or centerline
    identity = identity or direction
    reconstruction = reconstruction or identity
    extensions = extensions or reconstruction
    train = images[0]
    cells = layout(group, train)
    if cells is None:
        return None
    t, v, e = [codes(ims).astype("int16") for ims in images]
    stats = statistics(t[::6], cells)
    tables = [threshold(stats)] + [fit(stats, s)[0] for s in (42, 7)]
    costs = objective(
        torch.tensor(np.stack(tables, axis=1)), *statistics(v, cells)
    ).numpy()
    expected = [np.median(areas(t, cells, p), axis=0) for p in tables]
    for p, m in zip(tables[1:], expected[1:], strict=True):
        observed = areas(v, cells, p)
        if (m <= 0).any() or (observed < 0.5 * m).any() or (observed > 1.5 * m).any():
            return None
    outputs = [
        masks(e, cells, p, m, train.shape[1:3])
        for p, m in zip(tables, expected, strict=True)
    ]
    baseline = zip(*outputs, strict=True)
    if not (surfaces or extensions):
        return costs, baseline
    from .site_cell_surfaces import review

    scale = np.prod(train.shape[1:3]) / np.prod(cells.shape[1:])
    changes = [
        review(
            images,
            cells,
            p,
            float(np.median(m) * scale),
            extension_seed=seed if extensions else None,
            reconstruction=reconstruction,
            identity=identity,
            direction=direction,
            centerline=centerline,
        )
        for p, m, seed in zip(tables[1:], expected[1:], (42, 7), strict=True)
    ]

    def reviewed():
        for i, (control, *predicted) in enumerate(baseline):
            yield (
                control,
                *(c.get(i, m) for c, m in zip(changes, predicted, strict=True)),
            )

    return costs, reviewed()

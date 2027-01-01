"""Learn an inventory of recurring extents in a mobile population."""

import cv2 as cv
import numpy as np
import torch
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks
from torch import nn

from moving_remainder import discover, ranks
from normal_parts.motif_space import MotifSpace
from normal_parts.patch_search import PatchSearch


def modes(samples, radius):
    # Count distinct frames supporting each length instead of counting highlights.
    values = [[round(p[1]) for p in row if p[1] > 2 * p[2]] for row in samples]
    if not any(values):
        return None
    grid = np.arange(max(map(max, filter(bool, values))) + radius + 1)
    votes = np.array([np.isin(grid, row) for row in values])
    density = gaussian_filter1d(votes.mean(0), max(1, radius / 5))
    peaks = find_peaks(density)[0]
    supported = [
        l for l in peaks if votes[:, abs(grid - l) <= radius / 2].any(1).mean() > 0.5
    ]
    if len(supported) < 2:
        return None
    return np.array(supported)


def classify(parts, centers, radius):
    labels = []
    for _, length, width, *_ in parts:
        d = abs(centers - length)
        labels.append(
            1 + int(d.argmin()) if d.min() <= radius / 2 and length > 2 * width else 0
        )
    return np.array(labels, dtype=int)


def crops(image, parts, span):
    g = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
    v, u = np.mgrid[-1:1:24j, -1:1:64j]
    result = []
    for _, _, _, center, axis, _ in parts:
        side = np.array([-axis[1], axis[0]])
        grid = center + span * (u[..., None] * axis * 0.62 + v[..., None] * side * 0.22)
        result.append(
            cv.remap(
                g, grid.astype("f"), None, cv.INTER_LINEAR, borderMode=cv.BORDER_REFLECT
            )
        )
    return np.asarray(result, dtype="f").reshape(-1, 24, 64) / 127.5 - 1


@torch.random.fork_rng(devices=[])
def train(x, y, seed, steps=400):
    torch.manual_seed(seed)
    x = torch.from_numpy(x)[:, None]
    y = torch.from_numpy(y)
    groups = [torch.where(y == k)[0] for k in range(int(y.max()) + 1)]
    net = nn.Sequential(
        nn.Conv2d(1, 8, 5, 2, 2),
        nn.SiLU(),
        nn.Conv2d(8, 12, 3, 2, 1),
        nn.SiLU(),
        nn.Conv2d(12, 16, 3, 2, 1),
        nn.SiLU(),
        nn.Flatten(),
        nn.Linear(16 * 3 * 8, 32),
        nn.SiLU(),
        nn.Linear(32, len(groups)),
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.004)
    for _ in range(steps):
        ids = torch.cat([g[torch.randint(len(g), (16,))] for g in groups if len(g)])
        batch = x[ids]
        if torch.rand(()) < 0.5:
            batch = batch.flip(-1)
        if torch.rand(()) < 0.5:
            batch = batch.flip(-2)
        loss = nn.functional.cross_entropy(net(batch), y[ids])
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval()


def outline(shape, parts, labels, expected, centers, widths):
    counts = np.bincount(labels, minlength=len(expected) + 1)[1:]
    surplus = counts > expected
    if not surplus.any():
        return np.zeros(shape, bool)
    result = np.zeros(shape, "B")
    absent = np.flatnonzero(counts < expected)
    for p, label in zip(parts, labels, strict=True):
        if not label or not surplus[label - 1]:
            continue
        _, length, _, center, axis, _ = p
        i = label - 1
        start = -length / 2
        if len(absent) == 1 and counts.sum() == expected.sum():
            a, b = sorted([centers[i], centers[absent[0]]])
            start += a
            stop = start + b - a
        else:
            stop = length / 2
        side = np.array([-axis[1], axis[0]]) * widths[i] / 2
        corners = [
            center + t * axis + d * side
            for t, d in ((start, -1), (stop, -1), (stop, 1), (start, 1))
        ]
        cv.fillConvexPoly(result, np.rint(corners).astype("i"), 1)
    return result.astype(bool)


def prepare(images):
    search = PatchSearch.learn(images)
    if search is None:
        return None
    space = MotifSpace(search, images)
    samples = [space.extract(im) for im in images]
    count = discover(ranks(samples))
    rows = [row for _, row in samples]
    centers = modes(rows, space.radius)
    if centers is None or not count:
        return None
    labels = [classify(row, centers, space.radius) for row in rows]
    counts = [np.bincount(y, minlength=len(centers) + 1)[1:] for y in labels]
    expected = np.median(counts, 0).astype(int)
    if not expected.all() or expected.sum() != count:
        return None
    widths = np.array(
        [
            np.median(
                [
                    p[2]
                    for row, y in zip(rows, labels, strict=True)
                    for p, k in zip(row, y, strict=True)
                    if k == i + 1
                ]
            )
            for i in range(len(centers))
        ]
    )
    data = np.concatenate(
        [crops(im, row, centers.max()) for im, row in zip(images, rows, strict=True)]
    )
    return space, centers, expected, widths, data, np.concatenate(labels)


@torch.no_grad()
def proposals(data, nets, image):
    space, centers, expected, widths, *_ = data
    parts = space.extract(image)[1]
    hard = classify(parts, centers, space.radius)

    def draw(ids):
        return outline(image.shape[:2], parts, ids, expected, centers, widths)

    yield "length", draw(hard)
    x = torch.from_numpy(crops(image, parts, centers.max()))[:, None]
    for seed, net in nets.items():
        labels = ((net(x) + net(x.flip(-1))) / 2).argmax(1).numpy()
        yield f"net{seed}", draw(labels)
        yield f"agree{seed}", draw(np.where(labels == hard, labels, 0))

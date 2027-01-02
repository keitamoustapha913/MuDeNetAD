"""Discover recurrent spans among the objects left after compact part detection."""

from collections import Counter
from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .shared_mobile_extra import maxima, views
from .shared_mobile_extra import train as fithead
from .shared_mobile_lengths import direction, extract, segments
from .shared_mobile_remainder import Remainder, profiles
from .shared_mobile_templates import Space


def inventory(rows, r):
    """Keep distinct length modes whose positive multiplicity has a strict majority."""
    hist = Counter(v[0] for row in rows for v in row)
    tolerance = max(1, r // 4)
    peaks = {}
    for length, _ in hist.most_common():
        if any(abs(length - other) <= r for other in peaks):
            continue
        freq = [sum(abs(v[0] - length) <= tolerance for v in row) for row in rows]
        count, hits = Counter(freq).most_common(1)[0]
        if count and hits > len(rows) / 2:
            peaks[length] = count
    sizes = sorted(peaks)
    expected = tuple(peaks[s] for s in sizes)
    return np.array(sizes), expected


def align(images, rows, space, sizes, expected):
    """Assign the aligned ends of complete, clean sets to distinct local maxima."""
    r = space.radius
    clean = []
    for i, row in enumerate(rows):
        bysize = [[v for v in row if abs(v[0] - s) <= r // 4] for s in sizes]
        if tuple(map(len, bysize)) == expected:
            clean.append((i, [v for group in bysize for v in group]))
    if not clean:
        return {}
    crops = np.stack([extract(images[i], v) for i, row in clean for v in row])
    axis = direction(crops)
    result = {}
    for i, row in clean:
        pts = maxima(images[i], space)
        labels = {}
        for w, h, _, cx, cy, a in row:
            if (extract(images[i], (w, h, 0, cx, cy, a)) * axis).mean() < 0:
                a += 180
            u = np.array([np.cos(np.deg2rad(a)), np.sin(np.deg2rad(a))])
            start = [cx, cy] - u * (w / 2 - r // 2)
            dist = np.linalg.norm(pts - start, axis=1)
            if len(dist) and dist.min() < r * 0.6:
                labels[dist.argmin()] = (a % 360, int(abs(sizes - w).argmin()))
        if len(labels) == len(row) and len(pts) == 10:
            result[i] = labels
    return result


def grid(r, sizes, step=5):
    ang = np.deg2rad(np.arange(0, 360, step))[:, None, None]
    y, x = np.meshgrid(
        np.linspace(-r, r, 13), np.linspace(-r, sizes.max() + r / 2, 36), indexing="ij"
    )
    return np.stack(
        (x * np.cos(ang) - y * np.sin(ang), x * np.sin(ang) + y * np.cos(ang)), -1
    ).astype("f")


def sample(im, pts, coords):
    grid = coords[None] + pts[:, None, None, None, :].astype("f")
    return cv.remap(
        im, grid.reshape(-1, grid.shape[-2], 2), None, cv.INTER_LINEAR
    ).reshape(grid.shape[:-1])


@torch.random.fork_rng(devices=[])
def train(crops, labels, classes, seed, steps=400):
    torch.manual_seed(seed)
    x = torch.tensor(crops).float() / 128 - 1
    m = x.shape[2]
    targets = torch.tensor(
        [
            [i, int(j), round(a * m / 360) % m, c]
            for i, row in enumerate(labels)
            for j, (a, c) in row.items()
        ]
    )
    net = nn.Sequential(
        nn.Conv2d(1, 8, (3, 5), stride=(2, 2)),
        nn.SiLU(),
        nn.Conv2d(8, 12, 3, stride=2),
        nn.SiLU(),
        nn.Flatten(),
        nn.Linear(168, 32),
        nn.SiLU(),
        nn.Linear(32, classes + 1),
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.004)
    negatives = torch.tensor(
        [
            [i, j]
            for i, row in enumerate(labels)
            for j in range(x.shape[1])
            if j not in row
        ]
    )
    for step in range(steps):
        i, j, a, c = targets[torch.randint(len(targets), (64,))].T
        u, v = negatives[torch.randint(len(negatives), (64,))].T
        off = torch.randint(3, m - 2, (64,))
        batch = torch.cat(
            [x[i, j, a], x[i, j, (a + off) % m], x[u, v, torch.randint(m, (64,))]]
        )
        if step % 2:
            batch = batch.flip(1)
        out = net(batch[:, None])
        loss = F.binary_cross_entropy_with_logits(
            out[:, 0], (torch.arange(len(batch)) < 64).float()
        ) + F.cross_entropy(out[:64, 1:], c)
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.requires_grad_(False)


def scan(net, crops):
    x = torch.tensor(crops).float() / 128 - 1
    z = x.flatten(0, 1)[:, None]
    return ((net(z) + net(z.flip(2))) / 2).reshape(*x.shape[:2], -1)


def fit_space(images, area, k):
    mean = images.mean(0).astype("f")
    region = cv.resize(area.astype("B"), mean.shape[::-1]) > 0
    cut = cv.threshold(
        np.maximum(images - mean, 0).astype("B")[:, region], 0, 1, cv.THRESH_OTSU
    )[0]
    return Space(mean, region, cut, round(k * mean.shape[1] / 256))


@dataclass
class Detector:
    sizes: np.ndarray
    examples: int
    radius: int
    coords: np.ndarray
    peaks: list
    net: nn.Module
    head: nn.Module


def learn(images, compact, space, nt, seed):
    rows = [
        segments(im, points, space)
        for im, points in zip(images[:nt], compact[:nt], strict=True)
    ]
    sizes, expected = inventory(rows, space.radius)
    if expected != (1, 1):
        return None
    labels = align(images[:nt], rows, space, sizes, expected)
    if len(labels) <= nt // 2:
        return None
    coords = grid(space.radius, sizes)
    peaks = [maxima(im, space) for im in images]
    if any(len(p) != 10 for p in peaks[:nt]):
        return None
    crops = np.stack([sample(images[i], peaks[i], coords) for i in labels])
    net = train(crops, list(labels.values()), len(sizes), seed)
    tips = np.stack([views(images[i], peaks[i], space.radius) for i in labels])
    head = fithead(tips, list(map(list, labels.values())), seed)
    return Detector(sizes, len(labels), space.radius, coords, peaks, net, head)


def measure(images, model):
    """Rows hold endpoint score, alignment, length margin, x, y, angle and radius."""
    radius, coords = model.radius, model.coords
    rows = []
    for im, pts in zip(images, model.peaks, strict=True):
        if len(pts) < 3:
            rows.append(np.full((3, 7), np.nan))
            continue
        x = torch.tensor(views(im, pts, radius)).float() / 128 - 1
        scores = (
            sum(model.head(x.rot90(j, (-1, -2))[:, None])[:, 0] for j in range(4)) / 4
        )
        rank = scores.argsort(descending=True)[:3]
        z = scan(model.net, sample(im, pts[rank.numpy()], coords))
        angle = z[..., 0].argmax(1)
        winner = z[torch.arange(3), angle]
        rows.append(
            np.column_stack(
                [
                    scores[rank],
                    winner[:, 0],
                    winner[:, 1] - winner[:, 2],
                    pts[rank.numpy()],
                    angle * 360 / len(coords),
                    np.repeat(radius, 3),
                ]
            )
        )
    return np.stack(rows)


def paint(shape, row, start, stop, width):
    x, y, a, r = row[3:]
    u = np.array([np.cos(np.deg2rad(a)), np.sin(np.deg2rad(a))])
    center = [x, y] + u * ((start + stop) / 2 - int(r) // 2)
    corners = cv.boxPoints(
        (tuple(center), (float(stop - start), float(width)), float(a))
    )
    return (
        cv.fillConvexPoly(np.zeros(shape, "B"), np.round(corners * 2).astype("i"), 1)
        > 0
    )


def conflict(rows):
    d = rows[:, :2, 2]
    return np.sign(d[:, 0] * d[:, 1]) * np.abs(d).min(1)


def inspect(rows, mass, sizes, held, prior, free):
    second = rows[:held, 1, 0].min()
    third = max(0, rows[:held, 2, 0].max())
    lower = mass[:held].min()
    margin = conflict(rows)
    limit = max(0, margin[:held].max())
    if not np.isfinite(rows[:held]).all():
        return
    for name in ["count", "material", "shortage", "quantity", "length", "joint"]:
        out = list(prior)
        for i, row in enumerate(rows[held:]):
            if not np.isfinite(row).all():
                continue
            few = row[1, 0] < second
            low = mass[held + i] < lower
            if (
                (name == "count" and few)
                or (name == "material" and low)
                or (name in ("shortage", "quantity", "joint") and few and low)
            ):
                out[i] = free(i)
                continue
            if out[i].any():
                continue
            radius = int(row[0, -1])
            if (
                name in ("quantity", "joint")
                and row[2, 0] > third
                and row[:, 1].min() > 0
            ):
                short = row[:, 2] > 0
                out[i] = np.logical_or.reduce(
                    [
                        paint(out[i].shape, part, 0, sizes[int(not short[j])], radius)
                        for j, part in enumerate(row)
                        if (short == short[j]).sum() > 1
                    ]
                )
            elif (
                name in ("length", "joint")
                and margin[held + i] > limit
                and row[:2, 1].min() > 0
            ):
                out[i] = np.logical_or.reduce(
                    [
                        paint(out[i].shape, part, *sizes, round(radius * 0.85))
                        for part in row[:2]
                    ]
                )
        yield name, out


def evaluate_spans(
    healthy, images, points, nt, k, n, seed, review, xy, prior, *, extent=None
):
    held = len(healthy)
    gray = np.stack(
        [
            cv.resize(
                cv.cvtColor(im, cv.COLOR_BGR2GRAY),
                None,
                fx=0.5,
                fy=0.5,
                interpolation=cv.INTER_AREA,
            )
            for im in healthy + images
        ]
    )
    space = fit_space(gray[:nt], review.area, k)
    compact = (torch.cat([points, xy])[:, :n].numpy()[:, :, ::-1] + 0.5) * [
        gray.shape[2] / 128,
        gray.shape[1] / 96,
    ]
    compact = [np.c_[p, np.ones(n)] for p in compact]
    model = learn(gray, compact, space, nt, seed)
    if model is None:
        return
    sizes, examples = model.sizes, model.examples
    rows = measure(gray, model)
    bank = np.stack(
        [profiles(im, p, space) for im, p in zip(gray, compact, strict=True)]
    )
    remainder = Remainder.fit(space, n, bank[:nt], bank[nt:held])
    if remainder is None:
        return
    mass = remainder.scores(bank)

    def free(i):
        return review.options(images[i], review.area)["joint"]

    for name, pred in inspect(rows, mass, sizes, held, prior, free):
        yield f"spans_{name} sizes {sizes.tolist()} examples {examples}", pred
        if name == "joint" and extent is not None:
            yield from extent(gray, compact, space, nt, model, seed, rows, held, pred)

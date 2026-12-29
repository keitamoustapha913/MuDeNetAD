"""Find spatial partitions with repeatable foreground totals and learn cell edits."""

import itertools
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def foreground(images, background):
    return np.maximum(np.ptp(images, axis=-1).astype("f") - background - 25, 0)


def boundaries(mass, axis):
    """Split at minima of the normalized variance of cumulative foreground."""
    projection = mass.sum(axis)
    totals = projection.sum(1, keepdims=True)
    if np.any(totals <= 0):
        return None
    share = projection.cumsum(1) / totals
    mean = share.mean(0)
    spread = share.std(0) / np.sqrt((mean * (1 - mean)).clip(1e-4))
    cuts = (
        np.flatnonzero(
            (spread[1:-1] < spread[:-2])
            & (spread[1:-1] < spread[2:])
            & (spread[1:-1] < 0.04)
            & (mean[1:-1] > 0.05)
            & (mean[1:-1] < 0.95)
        )
        + 2
    )
    if not len(cuts):
        return None
    profile = projection.mean(0)
    support = np.flatnonzero(profile > 0.05 * profile.max())
    edges = np.r_[support[0], cuts, support[-1] + 1]
    widths = np.diff(edges)
    if widths.min() < 6 or widths.min() < 0.5 * widths.max():
        return None
    return edges


def totals(mass, cells):
    return np.stack([mass[:, y, x].sum((1, 2)) for y, x in cells], 1)


def discover(mass):
    xs, ys = boundaries(mass, 1), boundaries(mass, 2)
    if xs is None or ys is None:
        return None
    cells = [
        (slice(y, v), slice(x, u))
        for y, v in itertools.pairwise(ys)
        for x, u in itertools.pairwise(xs)
    ]
    values = totals(mass, cells)
    if np.any(values.mean(0) <= 0) or np.any(values.std(0) > 0.15 * values.mean(0)):
        return None
    return cells


def batch(mass, cells):
    h = max(y.stop - y.start for y, x in cells)
    w = max(x.stop - x.start for y, x in cells)
    data = np.zeros((len(mass), len(cells), h, w), dtype="f")
    for j, (y, x) in enumerate(cells):
        part = mass[:, y, x]
        data[:, j, : part.shape[1], : part.shape[2]] = part / 255
    return torch.from_numpy(data).flatten(0, 1).unsqueeze(1)


class CellNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.encode = nn.Sequential(
            nn.Conv2d(1, 8, 3, padding=1), nn.ReLU(), nn.Conv2d(8, 4, 1), nn.ReLU()
        )
        self.classify = nn.Sequential(nn.Linear(4, 16), nn.SiLU(), nn.Linear(16, 3))

    def forward(self, x):
        return self.classify(self.encode(x).sum((2, 3)))


@torch.random.fork_rng(devices=[])
def fit(x, seed, steps=300):
    torch.manual_seed(seed)
    net = CellNet()
    opt = torch.optim.AdamW(net.parameters(), lr=0.005)
    b = 32
    labels = torch.arange(3).repeat_interleave(b)
    for _ in range(steps):
        a, both = x[torch.randint(len(x), (2, b))]
        data = torch.cat([torch.zeros_like(a), a, torch.maximum(a, both)])
        loss = F.cross_entropy(net(data), labels)
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval()


@torch.no_grad()
def logits(net, x, n):
    out = torch.cat([net(group) for group in x.split(128)]).numpy().reshape(n, -1, 3)
    return out[:, :, [0, 2]] - out[:, :, 1:2]


@dataclass
class StableCells:
    background: np.ndarray
    cells: list
    net: CellNet
    limit: np.ndarray
    typical: np.ndarray

    @classmethod
    def learn(cls, train, val, seed):
        background = np.median(np.ptp(train, axis=-1), axis=0).astype("f")
        mass = foreground(train, background)
        cells = discover(mass)
        if cells is None:
            return None
        net = fit(batch(mass, cells), seed)
        validation = foreground(val, background)
        limit = logits(net, batch(validation, cells), len(val)).max((0, 1)).clip(0)
        return cls(background, cells, net, limit, np.median(totals(mass, cells), 0))

    def predict(self, images, *, rule=False):
        mass = foreground(images, self.background)
        if rule:
            ratios = totals(mass, self.cells) / self.typical
            low, high = ratios < 0.5, ratios > 1.5
        else:
            score = logits(self.net, batch(mass, self.cells), len(images))
            winner = score.argmax(2)
            low = (winner == 0) & (score[:, :, 0] > self.limit[0])
            high = (winner == 1) & (score[:, :, 1] > self.limit[1])
        masks = np.zeros_like(mass, dtype=bool)
        for j, (y, x) in enumerate(self.cells):
            masks[low[:, j], y, x] = True
            masks[high[:, j], y, x] = mass[high[:, j], y, x] > 0
        return masks


def interfaces(cells):
    """Enumerate interior edges once, in both orientations."""
    for axis in (0, 1):
        for pair in cells:
            span, across = pair[axis], pair[1 - axis]
            if any(
                other[axis] == span and other[1 - axis].start == across.stop
                for other in cells
            ):
                yield axis, span, across.stop


def edge_strength(images, cells):
    gray = images.min(3)
    values = []
    for axis, span, k in interfaces(cells):
        data = gray.swapaxes(1, 2) if axis else gray
        strip = data[:, span.start + 2 : span.stop - 2, k - 2 : k + 2]
        values.append(np.median(strip.max(2), axis=1))
    return np.stack(values, 1)


def missing_edges(images, cells, minimum):
    return mark_edges(images, cells, edge_strength(images, cells) < minimum)


def mark_edges(images, cells, weak):
    masks = np.zeros(images.shape[:3], bool)
    for j, (axis, span, k) in enumerate(interfaces(cells)):
        view = masks.swapaxes(1, 2) if axis else masks
        view[weak[:, j], span, k - 1 : k + 1] = True
    return masks


def profiles(images, cells, *, inside=False):
    """Median RGB profile across a boundary or through an adjacent cell."""
    strips = []
    for axis, span, k in interfaces(cells):
        data = images.swapaxes(1, 2) if axis else images
        if inside:
            left = next(cell[1 - axis] for cell in cells if cell[1 - axis].stop == k)
            k = (left.start + left.stop) // 2
        strip = data[:, span.start + 2 : span.stop - 2, k - 3 : k + 3]
        strips.append(np.median(strip, axis=1).reshape(len(images), -1))
    return torch.from_numpy(np.stack(strips, 1).astype("f") / 255)


@torch.random.fork_rng(devices=[])
def fit_edges(train, cells, seed, steps=250):
    torch.manual_seed(seed)
    edge = profiles(train, cells).flatten(0, 1)
    inner = profiles(train, cells, inside=True).flatten(0, 1)
    net = nn.Sequential(nn.Linear(edge.shape[1], 32), nn.SiLU(), nn.Linear(32, 1))
    opt = torch.optim.AdamW(net.parameters(), lr=0.01)
    labels = torch.arange(2, dtype=torch.float32).repeat_interleave(128)
    for _ in range(steps):
        ids = torch.randint(len(edge), (128,))
        x = torch.cat([inner[ids], edge[ids]])
        loss = F.binary_cross_entropy_with_logits(net(x).flatten(), labels)
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval()


@torch.no_grad()
def learned_edges(net, cells, val, test):
    limit = min(0.0, net(profiles(val, cells)).min().item())
    weak = net(profiles(test, cells)).squeeze(-1).numpy() < limit
    return mark_edges(test, cells, weak)

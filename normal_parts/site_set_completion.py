"""Discover repeatable sets and predict an omitted member without coordinates."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch
from torch import nn


def planes(image):
    small = cv.resize(image, (256, 192), interpolation=cv.INTER_AREA)
    return small, channels(small)


def channels(small):
    gray = cv.cvtColor(small, cv.COLOR_BGR2GRAY)
    closed = cv.morphologyEx(
        gray, cv.MORPH_CLOSE, cv.getStructuringElement(cv.MORPH_ELLIPSE, (5, 5))
    )
    return (
        gray,
        np.ptp(small, axis=2),
        cv.cvtColor(small, cv.COLOR_BGR2HSV)[:, :, 1],
        closed,
    )


def segments(field, level, bright):
    binary = np.uint8(field > level)
    _, labels, stats, _ = cv.connectedComponentsWithStats(
        binary if bright else 1 - binary
    )
    x, y, w, h, area = stats.T
    valid = (x > 0) & (y > 0) & (x + w < field.shape[1]) & (y + h < field.shape[0])
    return labels, np.where(valid, area, 0)


@dataclass(frozen=True)
class Group:
    channel: int
    level: int
    bright: bool
    low: int
    high: int
    count: int

    def regions(self, image):
        small, channels = planes(image)
        labels, areas = segments(channels[self.channel], self.level, self.bright)
        ids = np.flatnonzero((areas >= self.low) & (areas < self.high))
        return small, labels, ids

    def extract(self, image):
        small, labels, ids = self.regions(image)
        if len(ids) != self.count:
            return None
        values = []
        for i in ids:
            mask = labels == i
            pixels = small[mask]
            y, x = np.where(mask)
            eigen = np.linalg.eigvalsh(np.cov(np.stack([x, y])))
            values.append(
                np.r_[
                    np.log(len(pixels)), np.log1p(eigen), pixels.mean(0), pixels.std(0)
                ]
            )
        return np.array(values, "f")


def discover(images):
    return discover_sample(images[::12])


def discover_sample(sample):
    """Search the same proposals when the caller loads only the sampled images."""
    bank = [planes(im)[1] for im in sample]
    best = None
    for channel in range(4):
        for level in range(16, 256, 16):
            for bright in [True, False]:
                areas = [segments(p[channel], level, bright)[1] for p in bank]
                for low, high in [
                    (20, 50000),
                    (50, 50000),
                    (100, 50000),
                    (200, 50000),
                    (500, 50000),
                    (32, 128),
                    (64, 256),
                    (128, 512),
                    (256, 1024),
                ]:
                    subsets = [a[(a >= low) & (a < high)] for a in areas]
                    counts = np.array(list(map(len, subsets)))
                    k = int(np.bincount(counts).argmax())
                    if not 2 <= k <= 24:
                        continue
                    coverage = np.median([a.sum() for a in subsets if len(a) == k])
                    score = ((counts == k).mean(), k, coverage)
                    if best is None or score > best[0]:
                        best = score, Group(channel, level, bright, low, high, k)
    return None if best is None else best[1]


def collect(model, images):
    observed = [model.extract(im) for im in images]
    indices = [i for i, x in enumerate(observed) if x is not None]
    return np.array(indices, dtype=int), np.stack(
        [observed[i] for i in indices]
    ) if indices else np.empty((0, model.count, 9), "f")


def remaining(z):
    """Sort each visible property separately, without reading the hidden member."""
    k = z.shape[1]
    ids = np.arange(k)
    peers = np.stack([ids[ids != i] for i in ids])
    return np.sort(z[:, peers], axis=2)


@dataclass
class Memory:
    mean: np.ndarray
    scale: np.ndarray
    reference: np.ndarray
    trees: list
    slope: np.ndarray

    @classmethod
    def learn(cls, train):
        from scipy.spatial import cKDTree

        mean = train.mean((0, 1))
        scale = train.std((0, 1)).clip(0.001)
        z = (train - mean) / scale
        visible = remaining(z)
        n, k, d = z.shape
        matrix = visible.reshape(n * k, k - 1, d)
        trees = [cKDTree(matrix[:, :, j]) for j in range(d)]
        total = visible.sum(2)
        slope = (z * total).mean((0, 1)) / np.square(total).mean((0, 1)).clip(0.001)
        return cls(mean, scale, z.reshape(-1, d), trees, slope)

    def inputs(self, images):
        z = (images - self.mean) / self.scale
        visible = remaining(z)
        total = visible.sum(2)
        nearest = []
        for j, tree in enumerate(self.trees):
            _, idx = tree.query(visible[..., j], k=min(len(self.reference), 32))
            nearest.append(self.reference[idx, j].mean(-1))
        choices = np.stack(
            [
                np.zeros_like(z),
                -total,
                visible.mean(2),
                total * self.slope,
                np.stack(nearest, -1),
            ],
            2,
        )
        return torch.from_numpy(z), torch.from_numpy(choices)


def prepare(training):
    if len(training) < 12:
        raise ValueError("Too few complete sets")
    cut = len(training) // 5
    memory = Memory.learn(training[: -2 * cut])
    target, options = memory.inputs(training[-2 * cut : -cut])
    residual = options - target[:, :, None]
    evidence = torch.stack(
        [
            residual.square().mean((0, 1)),
            residual.abs().mean((0, 1)),
            options.square().mean((0, 1)),
            (residual.abs().flatten(0, 1)).quantile(0.9, dim=0),
        ],
        -1,
    )
    return memory, (evidence, *memory.inputs(training[-cut:]))


def fit(groups, seed, steps=400):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        net = nn.Sequential(nn.Linear(4, 16), nn.SiLU(), nn.Linear(16, 1))
        opt = torch.optim.AdamW(net.parameters(), lr=0.01)
        for step in range(steps):
            evidence, y, x = groups[step % len(groups)]
            weights = net(evidence).squeeze(-1).softmax(0)
            pred = (x * weights).sum(2)
            loss = (y - pred).square().mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
    return net.eval()


@torch.no_grad()
def errors(memory, evidence, images, nets):
    y, x = memory.inputs(images)
    options = list(x.unbind(2))
    shifted = []
    for net in nets:
        weights = net(evidence).squeeze(-1).softmax(0)
        pred = (x * weights).sum(2)
        options.append(pred)
        shifted.append(pred.roll(1, 0))
    return torch.stack(
        [(y - p).square().mean(2) for p in options + shifted], -1
    ).numpy()


def transfer(models, target, seed):
    return fit([data for root, (_, data) in models.items() if root != target], seed)


def envelope(group, images):
    support = np.zeros((192, 256), bool)
    for im in images:
        _, labels, ids = group.regions(im)
        if len(ids) == group.count:
            support |= np.isin(labels, ids)
    return support


def masks(group, image, alarms, support, stable):
    shape = image.shape[1::-1]

    def resize(x):
        return cv.resize(x.astype("B"), shape, interpolation=cv.INTER_NEAREST) > 0

    blank = np.zeros(image.shape[:2], bool)
    if alarms is None:
        return [
            blank,
            blank,
            blank,
            resize(support) if stable else blank,
            resize(support) if stable else blank,
        ]
    _, labels, ids = group.regions(image)
    if len(ids) != group.count:
        raise ValueError("Inconsistent component extraction")
    results = [
        resize(np.isin(labels, ids[alarm])) if alarm.any() else blank
        for alarm in alarms.T
    ]
    return [*results, *results[1:]]

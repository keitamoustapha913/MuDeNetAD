"""Estimate which sections of a proposed axis belong to a recurring part."""

import cv2 as cv
import numpy as np
import torch
from torch import nn

from .length_completion import groups


def positions(sizes, span):
    return np.arange(-span, sizes.max() + span, dtype="f")


def sample(gray, origins, axes, sizes, span):
    x = positions(sizes, span)
    y = np.linspace(-span, span, 17)
    grid = (
        origins[:, None, None]
        + axes[:, None, None] * x[:, None]
        + axes[:, None, None, ::-1] * [1, -1] * y[:, None, None]
    )
    return cv.remap(
        gray, grid.reshape(-1, len(x), 2).astype("f"), None, cv.INTER_LINEAR
    ).reshape(len(origins), len(y), len(x))


def examples(data, inventory, *, seed=42, side=0):
    images, rows, sizes, _, _, span = data
    rng = np.random.default_rng(seed)
    patches = []
    targets = []
    for im, r in zip(images, rows, strict=True):
        items = groups(r, sizes)
        if tuple(sorted(k for k, _ in items)) != inventory:
            continue
        gray = cv.cvtColor(im, cv.COLOR_BGR2GRAY)
        for k, ids in items:
            poses = np.repeat(r[ids], 2, 0)
            poses[1::2, 4] += np.pi
            angles = poses[:, 4] + rng.normal(0, span / sizes[k] * 0.22, len(poses))
            axes = np.stack([np.cos(angles), np.sin(angles)], 1)
            shift = rng.uniform(-span, span, len(poses))
            lateral = rng.normal(0, span * 0.16, len(poses))
            starts = (
                poses[:, 2:4]
                - (sizes[k] / 2 + shift[:, None]) * axes
                + lateral[:, None] * axes[:, ::-1] * [1, -1]
            )
            if side:
                starts += side * 2 * span * axes[:, ::-1] * [1, -1]
            patches.append(sample(gray, starts, axes, sizes, span))
            x = positions(sizes, span) - shift[:, None]
            targets.append((x >= 0) & (x < sizes[k]))
    if not patches:
        return None
    return torch.tensor(
        np.concatenate(patches), dtype=torch.float32
    ) / 128 - 1, torch.tensor(np.concatenate(targets), dtype=torch.float32)


@torch.random.fork_rng(devices=[])
def fit(samples, seed, steps=300):
    torch.manual_seed(seed)
    x, y = samples
    net = nn.Sequential(
        nn.Conv1d(17, 24, 7, padding=3),
        nn.SiLU(),
        nn.Conv1d(24, 16, 7, padding=3),
        nn.SiLU(),
        nn.Conv1d(16, 16, 7, padding=3),
        nn.SiLU(),
        nn.Conv1d(16, 1, 1),
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.004)
    for _ in range(steps):
        ids = torch.randint(len(x), (32,))
        logits = net(x[ids])[:, 0]
        loss = nn.functional.binary_cross_entropy_with_logits(logits, y[ids])
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval()


def detail(x):
    return x - nn.functional.avg_pool1d(x, 7, 1, 3)


def erase(samples):
    x, y = samples
    blurred = nn.functional.avg_pool1d(x, 9, 1, 4)
    return torch.cat([x, blurred]), torch.cat([y, torch.zeros_like(y)])


def training(samples, mode):
    if mode == "raw":
        return samples
    if mode == "erase":
        samples = erase(samples)
    x, y = samples
    return detail(x), y


@torch.no_grad()
def scores(net, mode, gray, poses, sizes, span):
    origins = np.stack([q[2] for q in poses])
    axes = np.stack([q[3] for q in poses])
    patches = sample(gray, origins, axes, sizes, span)
    x = torch.tensor(patches, dtype=torch.float32) / 128 - 1
    probabilities = net(x if mode == "raw" else detail(x))[:, 0].sigmoid().numpy()
    u = positions(sizes, span)
    target = (u >= 0) & (u < sizes[:, None])
    return (
        2 * (probabilities @ target.T) / (probabilities.sum(1)[:, None] + target.sum(1))
    )


def aligned(revision, image, row):
    pair = revision.direction.orient(image, row)
    if revision.offset is None:
        return pair
    return {s: revision.offset.correct(r) for s, r in pair.items()}


def separate(clean, blurred):
    """Split paired overlap scores at the gap with fewest classification errors."""
    clean = np.sort(clean)
    blurred = np.sort(blurred)
    values = np.unique(np.r_[clean, blurred])
    if len(values) < 2:
        return None
    cuts = (values[:-1] + values[1:]) / 2
    errors = (
        np.searchsorted(clean, cuts) + len(blurred) - np.searchsorted(blurred, cuts)
    )
    if errors.min() >= len(clean):
        return None
    return float(cuts[np.flatnonzero(errors == errors.min())[-1]])


@torch.no_grad()
def threshold(net, samples):
    x, _ = erase(samples)
    y = samples[1]
    normal, blurred = net(detail(x))[:, 0].sigmoid().chunk(2)
    return separate(
        *[
            (2 * (y * p).sum(1) / (y.sum(1) + p.sum(1))).numpy()
            for p in (normal, blurred)
        ]
    )


@torch.no_grad()
def length_error(nets, mode, samples):
    """Mean absolute error in occupied length after averaging axial probabilities."""
    x, y = samples
    if mode != "raw":
        x = detail(x)
    prediction = torch.stack([net(x)[:, 0].sigmoid() for net in nets.values()]).mean(0)
    return float((prediction.sum(1) - y.sum(1)).abs().mean())


def controls_for(data, inventory, valid, seed=7, *, side=0):
    from .extent_sets import proposals

    rows = [proposals(im, min_ratio=1.65) for im in valid]
    return examples((valid, rows, *data[2:]), inventory, seed=seed, side=side)


@torch.no_grad()
def side_threshold(net, controls, sides):
    """Compare occupancy along each healthy part with the adjacent parallel strips."""
    x, y = controls

    def overlap(values):
        p = net(values)[:, 0].sigmoid()
        return (2 * (p * y).sum(1) / (p.sum(1) + y.sum(1))).numpy()

    return separate(overlap(x), np.maximum(*(overlap(v) for v in sides)))


class Support:
    def __init__(self, nets, limits, mode):
        self.nets = nets
        self.limits = limits
        self.mode = mode

    @classmethod
    def select(cls, revision, data, valid, held):
        controls = controls_for(data, revision.model.inventory, valid)
        if controls is None:
            return None
        models = [
            cls.learn(revision, data, valid, held, mode=mode, controls=controls)
            for mode in ("raw", "erase")
        ]
        errors = {
            m.mode: length_error(m.nets, m.mode, controls)
            for m in models
            if m is not None
        }
        if not errors:
            return None
        best = min((m for m in models if m is not None), key=lambda m: errors[m.mode])
        best.errors = errors
        if best.mode == "raw":
            sides = [
                controls_for(data, revision.model.inventory, valid, side=d)[0]
                for d in (-1, 1)
            ]
            cuts = {s: side_threshold(n, controls, sides) for s, n in best.nets.items()}
            if all(v is not None for v in cuts.values()):
                best.limits = cuts
        return best

    @classmethod
    def learn(
        cls, revision, data, valid, held, *, mode="erase", paired=True, controls=None
    ):
        from .pose_shortfall import SEEDS

        inventory = revision.model.inventory
        samples = examples(data, inventory)
        if samples is None:
            return None
        train = training(samples, mode)
        nets = {s: fit(train, s) for s in SEEDS}
        if paired and mode == "erase":
            if controls is None:
                controls = controls_for(data, inventory, valid)
            if controls is None:
                return None
            cuts = {s: threshold(n, controls) for s, n in nets.items()}
            if any(v is None for v in cuts.values()):
                return None
            return cls(nets, cuts, mode)
        limits = {s: [] for s in SEEDS}
        for image, row in zip(valid, held, strict=True):
            gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
            for s, poses in aligned(revision, image, row).items():
                if tuple(sorted(q[0] for q in poses)) != inventory:
                    continue
                sim = scores(nets[s], mode, gray, poses, data[2], data[-1])
                limits[s].extend(
                    float(v[q[0]]) for v, q in zip(sim, poses, strict=True)
                )
        if not all(limits.values()):
            return None
        return cls(nets, {s: min(values) for s, values in limits.items()}, mode)

    def classify(self, image, pair, sizes, span):
        gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
        result = {}
        for s, poses in pair.items():
            sim = scores(self.nets[s], self.mode, gray, poses, sizes, span)
            if sim.max(1).min() < self.limits[s]:
                return None
            result[s] = [
                (int(k), *q[1:]) for k, q in zip(sim.argmax(1), poses, strict=True)
            ]
        return result

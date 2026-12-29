"""Estimate possible occupied intervals when both members of a pair are cut short."""

import numpy as np
import torch
from torch import nn

from . import extent_dense, site_shortfall, site_twin
from .axis_balance import outline

METHODS = ("surface_mark", "nearest_end", "longest_end", "joint_completion")


def fit(lengths, width, seed):
    """Learn a survival curve for each part from randomly censored healthy pairs."""
    pairs = torch.tensor(np.asarray(lengths), dtype=torch.float32)
    pairs = torch.cat([pairs, pairs.flip(1)])
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        net = nn.Sequential(
            nn.Linear(2, 32),
            nn.SiLU(),
            nn.Linear(32, 32),
            nn.SiLU(),
            nn.Linear(32, width),
        )
        opt = torch.optim.AdamW(net.parameters(), lr=0.01)
        positions = torch.arange(width)
        for _ in range(500):
            full = pairs[torch.randint(len(pairs), (128,))]
            cap = torch.rand_like(full) * width
            visible = torch.minimum(full, cap)
            logits = net(visible / width)
            loss = nn.functional.binary_cross_entropy_with_logits(
                logits, (positions < full[:, :1]).float()
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
    return net.eval()


@torch.no_grad()
def complete(net, visible, width):
    pair = torch.tensor(np.asarray(visible), dtype=torch.float32)
    logits = net(torch.stack((pair, pair.flip(0))) / width)
    # Include the ambiguous tail when either assignment remains plausible.
    return (logits.sigmoid() >= 0.25).sum(1).numpy()


def reliable(lengths, limits):
    expected, tolerance, _ = limits
    pairs = np.asarray(lengths)
    return pairs[(np.abs(np.sort(pairs, axis=1) - expected) <= tolerance).all(axis=1)]


def partner_audit(lengths, width, seed):
    """Hide the shorter member and compare intact and shuffled pair training."""
    train = np.asarray(lengths)[::2]
    test = np.sort(np.asarray(lengths)[1::2], axis=1)
    train = np.vstack([train, train[:, ::-1]])
    shuffled = train.copy()
    shuffled[:, 1] = np.random.default_rng(seed).permutation(train[:, 1])
    cap = round(np.median(train.min(1)) * 2 / 3)
    errors = {}
    for key, pairs in (("paired", train), ("shuffled", shuffled)):
        net = fit(pairs, width, seed)
        estimates = [complete(net, [cap, b], width)[0] for b in test[:, 1]]
        errors[key] = float(np.abs(estimates - test[:, 0]).mean())
    return errors


def review(twin, net, image):
    span = twin.span
    expected, tol, third = span.limits
    scores, ends, grid = extent_dense.observe(image, span.dense)
    if (
        len(scores) < 3
        or scores[1] <= 0
        or scores[2] > third
        or max(ends[:2]) >= expected[0] - tol
    ):
        return {}
    aligned = site_shortfall.align(twin, image, grid)
    if aligned is None:
        return {}
    axes, visible = aligned
    if max(visible) >= expected[0] - tol or max(visible) <= twin.head[2] + tol:
        return {}
    targets = complete(net, visible, axes.shape[2])

    def mask(stops):
        return outline(
            image.shape[:2],
            axes,
            twin.bounds,
            [
                (i, start, stop)
                for i, (start, stop) in enumerate(zip(visible, stops, strict=True))
                if stop > start
            ],
        )

    return {
        "nearest_end": mask([expected[0]] * 2),
        "longest_end": mask([expected[1]] * 2),
        "joint_completion": mask(targets),
    }


def extend(root, previous, inventory):
    from localization_metrics import load_mask

    from .data import load_normals, read

    result = {
        s: {key: list(v[METHODS[0]]) for key in METHODS} for s, v in previous.items()
    }
    for seed, (_, span) in inventory.items():
        if span is None:
            continue
        twin = site_twin.Twin.learn(span, load_normals(root / "train/good"), seed)
        if twin is None:
            continue
        val = load_normals(root / "validation/good")
        lengths = [extent_dense.observe(im, span.dense)[1][:2] for im in val]
        lengths = reliable(lengths, span.limits)
        if len(lengths) < 2:
            continue
        net = fit(lengths, twin.templates.shape[-1], seed)
        for i, path in enumerate(sorted(root.glob("test/*/*.png"))):
            image = read(path)
            choices = review(twin, net, image)
            if not choices:
                continue
            row = result[seed][METHODS[0]][i]
            shape = image.shape[:2]
            target = (
                np.zeros(shape, bool)
                if row[0]
                else load_mask(root, path.parent.name, path, shape)
            )
            for key, mask in choices.items():
                result[seed][key][i] = (
                    *row[:2],
                    mask.sum(),
                    row[3],
                    (mask & target).sum(),
                )
    return result

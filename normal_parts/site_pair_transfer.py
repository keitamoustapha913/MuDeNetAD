"""Learn reciprocal mixing on healthy material codes from other collections."""

import numpy as np
import torch
from torch import nn

from . import site_material_codes as codes
from .data import read
from .site_region_exchange import pair_features


def source(root, seed):
    paths = sorted((root / "train/good").glob("*.png"))[::6]
    sample = np.stack([codes.patches(read(p)) for p in paths])
    model = codes.fit(sample, seed)
    probs = codes.encode(model, sample)
    mode = probs.mean(0).argmax(-1)
    parts = [(mode == c, c) for c in np.unique(mode) if (mode == c).sum() >= 16]
    pairs = np.array(
        [(i, j) for i in range(len(parts)) for j in range(len(parts)) if i != j]
    )
    if not len(pairs):
        return None
    return pair_features(probs, parts, pairs)


def simulate(batch):
    """Distinguish two-way mixing from intact, one-way, absent and swapped pairs."""
    n = len(batch)
    values = batch.reshape(n, 2, 2)
    fraction = torch.rand(n, 2, 1)
    active = torch.rand_like(fraction) < 0.7
    fraction *= active
    swap = torch.rand(n, 1, 1) < 0.1
    fraction = torch.where(swap, 1.0, fraction)
    mixed = values * (1 - fraction) + values.flip((1, 2)) * fraction
    loss = torch.rand_like(fraction) < 0.15
    mixed *= torch.where(loss, torch.rand_like(fraction), 1.0)
    label = active.all(1) & ~loss.any(1) & ~swap[:, 0]
    return mixed.flatten(1), label.float()


def fit(banks, seed, *, steps=600, shuffle=False, reference=True):
    data = torch.from_numpy(np.concatenate([m.reshape(-1, 4) for m in banks]))
    baseline = torch.from_numpy(
        np.concatenate(
            [np.broadcast_to(m.mean(0), m.shape).reshape(-1, 4) for m in banks]
        )
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        net = nn.Sequential(
            nn.Linear(8, 48), nn.SiLU(), nn.Linear(48, 24), nn.SiLU(), nn.Linear(24, 1)
        )
        optimizer = torch.optim.AdamW(net.parameters(), lr=0.02)
        for _ in range(steps):
            indices = torch.randint(len(data), (1024,))
            x, y = simulate(data[indices])
            if shuffle:
                y = y.roll(1, 0)
            x = torch.cat(
                [x, x - baseline[indices] if reference else torch.zeros_like(x)], 1
            )
            loss = nn.functional.binary_cross_entropy_with_logits(net(x), y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    return net.eval()


METHODS = (
    "joint_repair",
    "reciprocal",
    "shuffled_pair",
    "observed_pair",
    "target_pair",
    "pair_half",
    "pair_transfer",
)


def decide(banks, groups, seed):
    train, val, test = groups
    center = train.mean(0)

    def score(data, x, *, reference=True, shuffle=False):
        net = fit(data, seed, reference=reference, shuffle=shuffle)
        features = np.concatenate([x, x - center if reference else np.zeros_like(x)], 2)
        return net(torch.from_numpy(features)).detach().squeeze(-1).sigmoid().numpy()

    both = np.concatenate([val, test])

    def alarms(values, threshold=0.8):
        return values[len(val) :] > np.maximum(threshold, values[: len(val)].max(0))

    conditioned = score(banks, both)
    return {
        "reciprocal": (test[:, :, [1, 3]] > val.max(0)[:, [1, 3]]).all(2),
        "shuffled_pair": alarms(score(banks, both, shuffle=True)),
        "observed_pair": alarms(score(banks, both, reference=False)),
        "target_pair": alarms(score([train], both)),
        "pair_half": alarms(conditioned, 0.5),
        "pair_transfer": alarms(conditioned),
    }


def replace(parts, pairs, flags, prior, truth):
    import cv2 as cv

    result = []
    for active, row, target in zip(flags, prior, truth, strict=True):
        if not active.any():
            result.append(row)
            continue
        indices = np.unique(pairs[active])
        grid = np.logical_or.reduce([parts[j][0] for j in indices])
        mask = (
            cv.resize(
                grid.astype("B"), target.shape[::-1], interpolation=cv.INTER_NEAREST
            )
            > 0
        )
        result.append((*row[:2], mask.sum(), row[3], (mask & target).sum()))
    return result


def compare(materials, features, banks, prior, truth, seed):
    parts = materials.parts
    pairs = np.array(
        [
            (a, b)
            for a, (_, i) in enumerate(parts)
            for b, (_, j) in enumerate(parts)
            if i != j
        ]
    )
    if not len(pairs) or not banks:
        return dict.fromkeys(METHODS[1:], prior)
    groups = [
        pair_features(codes.encode(materials.model, x), parts, pairs) for x in features
    ]
    flags = decide(banks, groups, seed)
    return {
        name: replace(parts, pairs, active, prior, truth)
        for name, active in flags.items()
    }


def other_banks(root, roots, seed):
    return [
        bank
        for other in roots
        if other.resolve() != root.resolve()
        and (bank := source(other, seed)) is not None
    ]


def extend(root, roots, previous, targets):
    """Use other collections only for the transferred relationship classifier."""
    from localization_metrics import load_mask

    result = {
        seed: dict.fromkeys(METHODS, rows["joint_repair"])
        for seed, rows in previous.items()
    }
    if not targets:
        return result
    paths = sorted(root.glob("test/*/*.png"))
    shape = read(paths[0]).shape[:2]
    truth = [
        load_mask(root, p.parent.name, p, shape)
        if p.parent.name != "good"
        else np.zeros(shape, bool)
        for p in paths
    ]
    features = [
        np.stack([codes.patches(read(p)) for p in images])
        for images in (
            sorted((root / "train/good").glob("*.png"))[::6],
            sorted((root / "validation/good").glob("*.png")),
            paths,
        )
    ]
    for seed, materials in targets.items():
        banks = other_banks(root, roots, seed)
        result[seed].update(
            compare(
                materials, features, banks, result[seed]["joint_repair"], truth, seed
            )
        )
    return result

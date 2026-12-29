"""Cross-check uncertain length edits with normal contour evidence."""

import numpy as np
import torch
from torch import nn


def profiles(rows, sizes):
    """Measure length agreement independently at each contour threshold."""
    sizes = np.asarray(sizes)
    levels = np.arange(32, 240, 12)
    out = np.zeros((len(sizes), len(levels)), np.float32)
    for i, size in enumerate(sizes):
        agreement = np.exp(-0.5 * ((rows[:, 0] / size - 1) / 0.04) ** 2)
        np.maximum.at(out[i], np.searchsorted(levels, rows[:, 5]), agreement)
    return out


def fit(training, sizes, seed, *, shuffle=False):
    """Contrast normal lengths with displaced queries on the same images."""
    rng = np.random.default_rng(seed)
    sizes = np.asarray(sizes)
    queries = np.linspace(0.6 * sizes.min(), 1.4 * sizes.max(), 128)
    negative = queries[(abs(queries[:, None] / sizes - 1) > 0.1).all(1)]
    x = torch.from_numpy(
        np.vstack(
            [
                profiles(rows, np.r_[sizes, rng.choice(negative, len(sizes))])
                for rows in training
            ]
        )
    )
    y = torch.tensor(
        np.tile(np.repeat([1.0, 0.0], len(sizes)), len(training)), dtype=torch.float32
    )
    if shuffle:
        y = y[rng.permutation(len(y))]
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        net = nn.Sequential(nn.Linear(x.shape[1], 16), nn.SiLU(), nn.Linear(16, 1))
        optimizer = torch.optim.AdamW(net.parameters(), lr=0.02)
        for _ in range(150):
            loss = nn.functional.binary_cross_entropy_with_logits(net(x).flatten(), y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    return net.eval()


@torch.no_grad()
def confidence(net, rows, sizes):
    return float(net(torch.from_numpy(profiles(rows, sizes))).sigmoid().min())


METHODS = ("calibrated", "thresholds", "scrambled", "confirmed", "reinspect")


def uncertain(record, limits):
    scores, lengths, _ = record
    expected, tolerance, third = limits
    # Keep confident duplicates, even if a different length also appears.
    distances = abs(lengths[:2, None] - expected)
    return scores[2] <= third and (distances.min(1) > tolerance).any()


def decisions(rows, sizes, net, control):
    repeated = all(
        len(np.unique(rows[abs(rows[:, 0] / size - 1) <= 0.04, 5])) >= 3
        for size in sizes
    )
    return {
        "thresholds": repeated,
        "scrambled": confidence(control, rows, sizes) >= 0.9,
        "confirmed": confidence(net, rows, sizes) >= 0.9,
    }


def extend(root, previous, inventory, origins, palette):
    from localization_metrics import load_mask

    from . import extent_dense, extent_sets
    from . import site_patch_palette as colors
    from .data import load_normals, read

    result = {
        s: {key: list(rows["calibrated"]) for key in METHODS}
        for s, rows in previous.items()
    }
    if not inventory:
        return result
    training = [extent_sets.proposals(im) for im in load_normals(root / "train/good")]
    sizes = extent_sets.modes(training[::8])
    if len(sizes) != 2:
        return result
    paths = sorted(root.glob("test/*/*.png"))
    banks, limits, nets = palette
    for seed, (model, span) in inventory.items():
        net = fit(training, sizes, seed)
        control = fit(training, sizes, seed, shuffle=True)
        shape, context = origins[seed]
        records = result[seed]
        for i, (path, row, initial, edit) in enumerate(
            zip(paths, records["calibrated"], shape, context, strict=True)
        ):
            if (
                initial[2]
                or not row[2]
                or row[2] != edit[2]
                or row[2] == model.boundary.sum()
            ):
                continue
            image = read(path)
            record = extent_dense.observe(image, span.dense)
            if not uncertain(record, span.limits):
                continue
            choices = decisions(extent_sets.proposals(image), sizes, net, control)
            empty = (*row[:2], 0, row[3], 0)
            for key, clear in choices.items():
                if clear:
                    records[key][i] = empty
            if not choices["confirmed"]:
                continue
            masks = colors.proposals(
                colors.fields(banks, image), limits, nets[seed], image.shape[:2]
            )
            mask = masks.get("expanded")
            records["reinspect"][i] = empty
            if mask is not None and mask.any():
                target = (
                    np.zeros_like(mask)
                    if row[0]
                    else load_mask(root, path.parent.name, path, image.shape[:2])
                )
                records["reinspect"][i] = (
                    *row[:2],
                    mask.sum(),
                    row[3],
                    (mask & target).sum(),
                )
    return result

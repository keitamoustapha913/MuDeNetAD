"""Find local properties whose totals are conserved across normal photographs."""

import cv2 as cv
import numpy as np
import torch
from torch import nn


def halves(mask):
    y, x = np.nonzero(mask)
    coords = np.stack([x, y], 1)
    t = np.arange(12) * np.pi / 12
    proj = coords @ np.stack([np.cos(t), np.sin(t)])
    return torch.tensor((proj >= np.median(proj, 0)).T, dtype=torch.float32)


def fit(train, mask, seed, steps=250):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        x = torch.from_numpy(train[:, mask])
        center = x.mean((0, 1))
        scale = x.std((0, 1)).clamp_min(1.0)
        x = (x - center) / scale
        splits = halves(mask)
        net = nn.Sequential(
            nn.Linear(x.size(-1), 24), nn.SiLU(), nn.Linear(24, 8), nn.Tanh()
        )
        opt = torch.optim.AdamW(net.parameters(), lr=0.01)
        for _ in range(steps):
            i = torch.randint(len(x), (24,))
            j = torch.randperm(x.size(1))[:192]
            v = net(x[i[:, None], j])
            left = splits[:, j]
            total = v.mean(1)
            part = torch.einsum("bnc,kn->bkc", v, left) / len(j)
            changed = part + (total[:, None] - part).roll(1, 0)
            within = total.var(0)
            mixed = changed.var(0).mean(0)
            loss = ((within + 0.0001) / (mixed + 0.0001)).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
    return net.eval(), center, scale


@torch.no_grad()
def measure(model, query, mask, n, control=False, statistics=False):
    net, center, scale = model
    x = (torch.from_numpy(query[:, mask]) - center) / scale
    v = x if control else net(x)
    total = v.mean(1)
    part = torch.einsum("bnc,kn->bkc", v[:n], halves(mask)) / v.size(1)
    rest = total[:n, None] - part
    independent = (part.var(0) + rest.var(0)).mean(0)
    regular = total[:n].var(0)
    ratio = (independent + 0.0001) / (regular + 0.0001)
    diff = (total - total[:n].median(0).values).abs()
    relative = diff / diff[:n].amax(0).clamp_min(0.001)
    best = int(ratio.argmax())
    result = (
        float(ratio[best]),
        relative[n:, best].numpy(),
        relative[n:].amax(1).numpy(),
    )
    if statistics:
        # How much of the variation is coherent over large portions of the region?
        spatial = v[:n].var(1).mean(0)
        moving = v[:n].var(0).mean(0)
        return (
            *result,
            [
                float((independent / (spatial + 0.0001))[best]),
                float((moving / (spatial + 0.0001))[best]),
            ],
        )
    return result


def outline(mask):
    return cv.dilate(mask.astype("f"), np.ones((3, 3), "uint8"))


def choose(records, starts, index, minimum, threshold, motion=False):
    """Require the same region to pass both validation and query checks."""
    values = []
    for record in records:
        ratios, scores = zip(*(record[s] for s in starts), strict=True)
        a = np.asarray(scores)
        if a.ndim != 3 or a.shape[-1] != 2 or not np.isfinite(a).all():
            raise ValueError("Invalid balance measurements")
        reliable = min(ratios) >= minimum
        if motion:
            for start in starts:
                coherent, moving = record["stats"][start]
                reliable &= coherent >= 0.02 and moving >= 0.5
        values.append(a[:, :, index].min(0) if reliable else np.zeros(a.shape[1]))
    value = np.stack(values)
    return np.where(value.max(0) > threshold, value.argmax(0), -1)


def evidence(train, query, masks, n):
    records = []
    for mask in masks:
        item = {"stats": {}}
        for seed in (42, 7):
            model = fit(train, mask, seed)
            ratio, best, strongest, stats = measure(
                model, query, mask, n, statistics=True
            )
            item["stats"][str(seed)] = stats
            item[str(seed)] = (
                ratio,
                np.column_stack([best, strongest]).astype(float).round(4),
            )
        records.append(item)
    return records


def inspect(
    train, validation, photos, prior, minimum=2.0, threshold=1.5, index=0, replace=True
):
    from .site_density import regions
    from .site_mix import describe

    train = np.stack([describe(im) for im in train])
    masks = regions(train)
    if not masks:
        return list(prior)
    query = np.stack([describe(im) for batch in (validation, photos) for im in batch])
    records = evidence(train, query, masks, len(validation))
    selected = choose(records, ("42", "7"), index, minimum, threshold, motion=True)
    results = []
    for j, old in zip(selected, prior, strict=True):
        if j < 0 or (not replace and old.any()):
            results.append(old)
            continue
        proposed = cv.resize(outline(masks[j]), old.shape[::-1]) > 0.5
        results.append(proposed if old.sum() <= 1.2 * proposed.sum() else old)
    return results


def single_group_inspect(train, validation, photos, prior):
    """Apply the shared balance test only within a single appearance population."""
    from .discovery import appearance_modes
    from .site_hide import describe

    train = list(train)
    if len(np.unique(appearance_modes(np.stack([describe(im) for im in train])))) > 1:
        return list(prior)
    return inspect(train, validation, photos, prior)

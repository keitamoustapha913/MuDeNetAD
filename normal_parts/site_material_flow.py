"""Model native texture inside discovered compartments with a conditional flow."""

import cv2 as cv
import numpy as np
import torch

from . import site_item_density as density
from . import site_material_interleaving as identity
from . import site_texture_regions as texture
from .data import read
from .site_cell_palette import codes, components, palette


def groups(train):
    cells = texture.discover(train, subdivide=False)
    if cells is None:
        return None
    regions = texture.discover(train)
    if regions is None:
        return None
    pairs = []
    for cell in cells:
        members = np.flatnonzero((regions & cell).any((1, 2)))
        if len(members) == 2:
            pairs.append(members)
    return (regions, pairs) if pairs else None


def features(paths):
    return np.stack([density.descriptors(read(p))[4::8, 4::8] for p in paths])


def context(regions):
    y, x = np.indices(regions.shape[1:], dtype="f")
    positions = [y / y.shape[0] * 2 - 1, x / x.shape[1] * 2 - 1]
    soft = [cv.blur(r.astype("f"), (5, 5)) for r in regions]
    return torch.from_numpy(np.dstack(positions + soft).reshape(-1, len(regions) + 2))


@torch.no_grad()
def scores(model, queries, conditions):
    net, mean, scale = model
    fields = []
    for start in range(0, len(queries), 8):
        batch = torch.from_numpy(queries[start : start + 8])
        x = (batch.flatten(1, 2) - mean) / scale
        values = net(x, conditions.expand(len(batch), -1, -1))
        fields.append(values.reshape(batch.shape[:-1]).numpy())
    return np.concatenate(fields)


def mixed_regions(predictions, regions, pairs):
    """Distinguish two dispersed textures from disappearance of one texture."""
    valid, test, train = predictions
    p = np.concatenate([train, valid, test])
    h = len(train) + len(valid)
    result = np.zeros((len(test), len(regions)), bool)
    for pair in pairs:
        cell = regions[pair].any(0)
        ambiguity, share = identity.spread(p, cell, pair)
        cores = [
            cv.erode(regions[i].astype("B"), np.ones((7, 7), "B")) > 0 for i in pair
        ]
        if not all(c.any() for c in cores):
            continue
        own = np.stack(
            [p[:, c, i].mean(1) for c, i in zip(cores, pair, strict=True)], 1
        ).min(1)
        if own[:h].min() <= 0.5:
            continue
        alarms = (
            (ambiguity[h:] > ambiguity[:h].max())
            & (share[h:] > share[:h].min() * 2 / 3)
            & (own[h:] < 0.9 * own[:h].min())
        )
        result[:, pair] |= alarms[:, None]
    return result


def calibrated(values, regions, n, *, width=3, margin=0):
    """Measure unusualness relative to the strongest healthy response per region."""
    smooth = np.stack([cv.blur(im, (width, width)) for im in values])
    fields = np.zeros_like(smooth[n:])
    for region in [*regions, ~regions.any(0)]:
        if margin:
            kernel = np.ones((2 * margin + 1,) * 2, "B")
            region = cv.erode(region.astype("B"), kernel) > 0
        if not region.any():
            continue
        limit = smooth[:n, region].max()
        if limit > 0:
            fields[:, region] = smooth[n:, region] / limit
    return fields


def outline(field, shape):
    if field.max() <= 1:
        return np.zeros(shape, bool)
    native = cv.resize(field, shape[::-1])
    return components(native, 0.99 * native.max(), 0.4)


def prepare(root, train):
    layout = groups(train)
    if layout is None:
        return None
    regions, pairs = layout
    paths = sorted(root.glob("train/good/*.png"))[::4]
    valid = sorted(root.glob("validation/good/*.png"))
    tests = sorted(root.glob("test/*/*.png"))
    shape = read(paths[0]).shape[:2]
    native = np.stack(
        [
            cv.resize(r.astype("B"), shape[::-1], interpolation=cv.INTER_NEAREST) > 0
            for r in regions
        ]
    )
    grid = native[:, 4::8, 4::8]
    if any(not cv.erode(r.astype("B"), np.ones((7, 7), "B")).any() for r in grid):
        return None
    bank = features(paths)
    query = features(valid + tests)
    table = palette(read(p) for p in sorted(root.glob("train/good/*.png")))

    def novelty(path):
        return cv.blur(table[codes(read(path))], (7, 7))

    limit = 1.5 * max(novelty(p).max() for p in valid)
    return native, pairs, grid, bank, query, len(valid), (novelty, limit, tests)


POLICIES = (
    "outline",
    "mixing",
    "confirmed",
    "region",
    "core",
    "both",
    "inventory",
    "transfer",
    "novelty",
)


def transfer(predictions, regions, pairs):
    """Check individual foreign materials and total coverage of isolated regions."""
    valid, test, train = predictions
    p = np.concatenate([train, valid, test])
    h = len(train) + len(valid)
    out = np.zeros(test.shape[:3], "f")
    shortage = np.zeros(len(test), bool)
    isolated = [
        [i] for i in range(len(regions)) if not any(i in pair for pair in pairs)
    ]
    for group in [*pairs, *isolated]:
        region = regions[group].any(0)
        other = [i for i in range(len(regions)) if i not in group]
        if len(group) > 1:
            other.append(len(regions))
        else:
            coverage = p[:, region, group[0]].mean(1)
            extended = cv.dilate(region.astype("B"), np.ones((7, 7), "B")) > 0
            wide = p[:, extended, group[0]].mean(1)
            shortage |= (coverage[h:] < coverage[:h].min()) & (
                wide[h:] < 1.05 * wide[:h].min()
            )
        amount = p[:, region][:, :, other].sum(1)
        above = (amount[h:] > amount[:h].max(0)).any(1)
        out[above] += test[above][..., other].sum(-1) * region
    return out, shortage


def proposals(native, mixed, full, interior, supported, retain, foreign, color):
    shape = native.shape[1:]
    blank = np.zeros(shape, bool)
    novelty, limit, paths = color
    for flags, a, b, keep, preserve, extra, path in zip(
        mixed, full, interior, supported, retain, foreign, paths, strict=True
    ):
        if flags.any():
            yield (native[flags].any(0),) * (len(POLICIES) - 1)
        elif keep:
            yield (None,) * (len(POLICIES) - 1)
        else:
            local = outline(np.maximum(a, b), shape)
            inventory = None if preserve else local
            moved = inventory
            if extra.max() > 0.5:
                moved = cv.resize(extra, shape[::-1]) > 0.5
            final = moved
            if moved is not None and not moved.any():
                final = components(novelty(path), limit, 0.05)
            yield (
                None,
                blank,
                outline(a, shape),
                outline(b, shape),
                local,
                inventory,
                moved,
                final,
            )


def inspect(prepared, seed, supported, occupied, tails):
    native, pairs, grid, bank, query, n, color = prepared
    predictions = identity.classify(
        (bank, query[:n], query[n:]), grid, seed, include_train=True
    )
    if predictions is None:
        return None
    mixed = mixed_regions(predictions, grid, pairs)
    conditions = context(grid)
    model = density.fit(bank, seed, context=conditions)
    raw = scores(model, query, conditions)
    foreign, shortage = transfer(predictions, grid, pairs)
    return proposals(
        native,
        mixed,
        calibrated(raw, grid, n),
        calibrated(raw, grid, n, margin=2),
        supported,
        occupied & (tails | shortage),
        foreign,
        color,
    )

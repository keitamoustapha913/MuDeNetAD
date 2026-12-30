"""Learn where patches belong and split stable regions by predictable location."""

import cv2 as cv
import numpy as np
import torch
from torch import nn

from .site_material_codes import patches


def fit(data, cells, seed, steps=500):
    active = cells.any(0)
    y, x = np.where(active)
    target = torch.tensor(
        np.column_stack([x / active.shape[1], y / active.shape[0]]), dtype=torch.float32
    )
    target = (target - target.mean(0)) / target.std(0).clamp_min(0.01)
    features = torch.from_numpy(data[:, active])
    mean = features.mean((0, 1))
    std = features.std((0, 1)).clamp_min(0.001)
    features = (features - mean) / std
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        net = nn.Sequential(
            nn.Linear(features.shape[-1], 48),
            nn.SiLU(),
            nn.Linear(48, 24),
            nn.SiLU(),
            nn.Linear(24, 2),
        )
        opt = torch.optim.AdamW(net.parameters(), lr=0.005)
        for _ in range(steps):
            sites = torch.randint(len(x), (1024,))
            photos = torch.randint(len(data), (1024,))
            loss = (net(features[photos, sites]) - target[sites]).square().mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
    return net.eval(), mean, std


@torch.no_grad()
def embed(model, data):
    net, mean, std = model
    x = (torch.from_numpy(data) - mean) / std
    return net(x).numpy()


def partition(train, held, cell):
    centers = train[:, cell].mean(0)
    mean = centers.mean(0)
    _, _, axes = np.linalg.svd(centers - mean, full_matrices=False)
    score = (centers - mean) @ axes[0]
    sides = score > 0
    for _ in range(10):
        if sides.all() or not sides.any():
            return 0, None
        split = (score[sides].mean() + score[~sides].mean()) / 2
        sides = score > split
    if not 0.2 <= sides.mean() <= 0.8:
        return 0, None
    labels = cell.copy()
    labels[cell] = sides
    children = np.stack([labels, cell & ~labels])

    def error(region):
        reference = train[:, region].mean((0, 1))
        return np.square(held[:, region] - reference).sum()

    reliability = 1 - sum(error(m) for m in children) / max(float(error(cell)), 1e-8)
    return reliability, children


def inputs(images):
    return np.stack([patches(im) for im in images])


def resize(cells, shape):
    return np.stack(
        [
            cv.resize(m.astype("B"), shape[::-1], interpolation=cv.INTER_NEAREST) > 0
            for m in cells
        ]
    )


def scarcity(data, regions, seed, dim=128):
    """Check for absent patch types using lower tails along random directions."""
    rng = np.random.default_rng(seed)
    scores = []
    for region in regions:
        sample = data[0][:, region]
        mean = sample.mean((0, 1))
        scale = sample.std((0, 1)).clip(0.001)
        directions = rng.normal(size=(sample.shape[-1], dim)).astype("f")

        def quantiles(
            rows, region=region, mean=mean, scale=scale, directions=directions
        ):
            projection = ((rows[:, region] - mean) / scale) @ directions
            k = int(0.03 * projection.shape[1])
            return np.partition(projection, k, axis=1)[:, k, :]

        train, val, test = [
            np.concatenate([quantiles(x[i : i + 12]) for i in range(0, len(x), 12)])
            for x in data
        ]
        center = train.mean(0)
        spread = train.std(0).clip(0.01)
        limit = ((np.vstack([train, val]) - center) / spread).max()
        scores.append(((test - center) / spread).max(1) > limit)
    return np.stack(scores, axis=1)


def departures(model, data, regions):
    from . import site_material_codes as material

    parts = [(m, None) for m in regions]
    rows = [
        np.concatenate(
            [
                material.describe(model, parts, x[i : i + 16])
                for i in range(0, len(x), 16)
            ]
        )
        for x in data
    ]
    center, precision, limit = material.calibrate(*rows[:2])
    return material.distance(rows[2], center, precision) > limit


def subdivide(model, train, val, cells):
    a = embed(model, train)
    b = embed(model, val)
    regions = []
    gains = []
    for cell in cells:
        gain, children = partition(a, b, cell)
        gains.append(float(gain))
        if gain > 0.5:
            regions.extend(children)
        else:
            regions.append(cell)
    return gains, np.stack(regions)


def evaluate(
    images,
    group,
    *,
    inventory=False,
    mixed=False,
    departures_review=False,
    item_vacancy=False,
    misplaced_texture=False,
    crop_inventory=False,
    material_boundary=False,
):
    from .site_cell_conservation import layout

    train, val, test = images
    base = layout(group, train)
    if base is None:
        return None
    small = inputs(train[::6])
    held = inputs(val)
    cells = resize(base, small.shape[1:3])
    if (cells.sum((1, 2)) < 2).any():
        return None
    fitted = []
    for seed in (42, 7):
        model = fit(small, cells, seed)
        gains, regions = subdivide(model, small, held, cells)
        if len(regions) == len(cells):
            return None
        fitted.append((seed, model, gains, regions))
    data = (inputs(train), held, inputs(test))
    overrides = {}
    mixed = mixed or departures_review
    memory = {} if mixed else None
    outputs = []
    for seed, model, _, regions in fitted:
        flags = departures(model, data, np.concatenate([cells, regions]))
        split = flags[:, len(cells) :]
        missing = scarcity(data, regions, seed)
        for areas, alerts in [
            (cells, flags[:, : len(cells)]),
            (regions, split),
            (regions, split | missing),
        ]:
            outputs.append(np.stack([areas[row].any(0) for row in alerts]))
        if inventory or mixed:
            from .site_part_inventory import review

            overrides[len(outputs) - 1] = review(
                images, group, regions, split | missing, seed, memory=memory
            )

        if mixed:
            from . import site_material_interleaving as mix

            changes = mix.review(
                data,
                cells,
                regions,
                split | missing,
                seed,
                dominance=departures_review,
                material_boundary=material_boundary,
            )
            overrides[len(outputs) - 1].update(changes)
            if departures_review:
                from . import site_region_departures

                active = overrides[len(outputs) - 1]
                prior = [active.get(i, mask) for i, mask in enumerate(outputs[-1])]
                active.update(
                    site_region_departures.review(
                        images, group, cells, regions, seed, prior
                    )
                )

                if item_vacancy:
                    from . import site_item_vacancy

                    prior = [active.get(i, mask) for i, mask in enumerate(outputs[-1])]
                    active.update(
                        site_item_vacancy.review(
                            images, group, base, cells, prior, seed
                        )
                    )

                if misplaced_texture:
                    from . import site_misplaced_texture

                    prior = [active.get(i, mask) for i, mask in enumerate(outputs[-1])]
                    active.update(
                        site_misplaced_texture.review(
                            images, group, base, cells, regions, prior, seed
                        )
                    )

                if crop_inventory:
                    from . import site_crop_inventory

                    prior = [active.get(i, mask) for i, mask in enumerate(outputs[-1])]
                    active.update(
                        site_crop_inventory.review(
                            images, group, cells, regions, prior, seed
                        )
                    )

    def predictions():
        for i, row in enumerate(zip(*outputs, strict=True)):
            masks = resize(row, train.shape[1:3])
            for j, changes in overrides.items():
                if i in changes:
                    masks[j] = resize([changes[i]], train.shape[1:3])[0]
            yield masks

    return [entry[2] for entry in fitted], predictions()

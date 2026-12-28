"""Find visible bodies whose usual colored surface has disappeared."""

from itertools import chain

import cv2 as cv
import numpy as np
import torch
from torch import nn

from . import reciprocal_boundary, reciprocal_inventory
from .reciprocal_tilt import color_cut, support_mask


def halves(raw, axis):
    image = raw.swapaxes(0, 1) if axis else raw
    half = image.shape[1] // 2
    return image[:, :half], image[:, ::-1][:, :half]


def candidates(train, val, test, axis, width):
    """Require paired color support throughout healthy data."""
    cut = color_cut(train)
    k = len(train) + len(val)
    selected = []
    for i, raw in enumerate(chain(train, val, test)):
        image = raw.swapaxes(0, 1) if axis else raw
        present = [
            support_mask(side, cut, width).any() for side in (image, image[:, ::-1])
        ]
        if i < k:
            if not all(present):
                return []
        elif sum(present) == 1:
            selected.append((i - k, int(present[0])))
    return selected


def features(side, width):
    gray = cv.cvtColor(side, cv.COLOR_BGR2GRAY).astype("f") / 255
    channels = [gray]
    for factor in (0.25, 0.5, 1, 2):
        size = 2 * round(width * factor) + 1
        kernel = np.ones((size, size), "uint8")
        mean = cv.blur(gray, (size, size))
        deviation = np.sqrt(
            np.maximum(0, cv.blur(gray * gray, (size, size)) - mean * mean)
        )
        channels.extend(
            [mean, deviation, cv.erode(gray, kernel), cv.dilate(gray, kernel)]
        )
    return np.stack(channels, 2)


def samples(train, masks, axis, width, seed):
    """Sample interior and exterior pixels away from uncertain coarse boundaries."""
    rng = np.random.default_rng(seed)
    rows = []
    for i, raw in enumerate(train):
        j = i % 2
        side = halves(raw, axis)[j]
        mask = masks[i, j]
        coords = [
            np.where(cv.erode(np.uint8(mask == sign), np.ones((3, 3), "uint8")))
            for sign in (0, 1)
        ]
        if any(not len(y) for y, _ in coords):
            continue
        data = features(side, width)
        for y, x in coords:
            idx = rng.integers(len(y), size=64)

            native = []
            for dim, a in enumerate((y, x)):
                scale = side.shape[dim] / mask.shape[dim]
                offset = rng.integers(max(1, int(scale)), size=len(idx))
                native.append((a[idx] * scale + offset).astype(int))
            rows.append(data[tuple(native)])
    return np.asarray(rows)


def fit(rows, seed, linear, steps=300):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        size = rows.shape[-1]
        x = torch.tensor(rows.reshape(-1, size), dtype=torch.float32)
        y = torch.arange(len(x)) // rows.shape[1] % 2
        model = (
            nn.Linear(size, 1)
            if linear
            else nn.Sequential(nn.Linear(size, 24), nn.SiLU(), nn.Linear(24, 1))
        )
        opt = torch.optim.AdamW(model.parameters(), lr=0.025)
        for _ in range(steps):
            indices = torch.randint(len(x), (512,))
            loss = nn.functional.binary_cross_entropy_with_logits(
                model(x[indices])[:, 0], y[indices].float()
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
        return model


def connected(active, mask):
    """Select the predicted region with the most support from the coarse body."""
    labels = cv.connectedComponents(active.astype("uint8"))[1]
    prior = cv.resize(
        mask.astype("uint8"), active.shape[::-1], interpolation=cv.INTER_NEAREST
    )
    hits = np.bincount(labels[prior > 0])
    if len(hits) < 2:
        return None
    return labels == hits[1:].argmax() + 1


@torch.no_grad()
def segment(models, data):
    tensor = torch.from_numpy(data)
    return {name: model(tensor).numpy()[:, :, 0] > 0 for name, model in models.items()}


def largest(active):
    """Measure the dominant region and its strongest competitor."""
    _, labels, stats, _ = cv.connectedComponentsWithStats(active.astype("uint8"))
    sizes = stats[1:, cv.CC_STAT_AREA]
    if not len(sizes):
        return None, 0, 0
    order = sizes.argsort()
    return (
        labels == order[-1] + 1,
        int(sizes[order[-1]]),
        int(sizes[order[-2]]) if len(order) > 1 else 0,
    )


def calibrate(models, val, axis, width, *, profiles=None):
    """Abstain when intact and distractor areas overlap on validation photos."""
    sizes = {name: [] for name in models}
    for raw in val:
        for side in halves(raw, axis):
            for name, active in segment(models, features(side, width)).items():
                region, area, other = largest(active)
                sizes[name].append((area, other))
                if profiles is not None and name == "neural":
                    curve = reciprocal_boundary.profile(side, region, round(width))
                    if curve is not None:
                        profiles.append(curve)
    limits = {}
    for name, pairs in sizes.items():
        if pairs:
            intact, other = np.array(pairs).T
            if intact.min() > other.max():
                limits[name] = (intact.min() + other.max()) / 2
    return limits


def compare(train, val, test, masks, axis, width, seed, *, inventory=False):
    chosen = candidates(train, val, test, axis, width)
    if not chosen and not inventory:
        return {}
    rows = samples(train, masks, axis, width, seed)
    if len(rows) < 16:
        return {}
    models = {name: fit(rows, seed, name == "linear") for name in ("linear", "neural")}
    profiles = []
    limits = calibrate(models, val, axis, width, profiles=profiles)
    results = {name: {} for name in (*models, "coarse")}
    results.update({"direct_" + name: {} for name in limits})
    for i, j in chosen:
        side = halves(test[i], axis)[j]
        prior = masks[len(train) + len(val) + i, j]
        regions = {}
        active_masks = segment(models, features(side, width))
        if masks[len(train) + len(val) + i].any((1, 2)).all():
            regions["coarse"] = cv.resize(
                prior.astype("uint8"), side.shape[1::-1], interpolation=cv.INTER_NEAREST
            )
            for name, active in active_masks.items():
                regions[name] = connected(active, prior)
        for name, limit in limits.items():
            region, area, _ = largest(active_masks[name])
            if area > limit:
                regions["direct_" + name] = region
        for name, region in regions.items():
            if region is None:
                continue
            result = np.zeros(test[i].shape[:2], bool)
            oriented = result.T if axis else result
            view = oriented[:, ::-1] if j else oriented
            view[:, : side.shape[1]] = region
            results[name][i] = result
    if inventory and limits:
        available = {name: models[name] for name in limits}

        def predict(raw):
            image = raw.swapaxes(0, 1) if axis else raw
            return segment(available, features(image, width))

        for label, changes in reciprocal_inventory.compare(
            val, test, axis, limits, predict
        ).items():
            results["inventory_" + label] = changes
        if "direct_neural" in results:
            regions = {
                **results["direct_neural"],
                **results.get("inventory_position_neural", {}),
            }
            results["boundary_fixed"] = reciprocal_boundary.expand(
                regions, round(width / 2)
            )
            results["boundary_gradient"] = reciprocal_boundary.expand(
                regions, reciprocal_boundary.offset(profiles)
            )
    return results

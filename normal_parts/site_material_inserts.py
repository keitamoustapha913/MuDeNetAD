"""Learn local material appearance from synthetic inserts in discovered regions."""

import cv2 as cv
import numpy as np
import torch
from torch import nn

from . import site_part_inventory as inventory
from .site_cell_conservation import layout


def features(img, coords):
    t = torch.tensor(img.astype("f")).permute(0, 3, 1, 2)
    return torch.cat(
        [
            (t - 120) / 80,
            (t - nn.functional.avg_pool2d(t, 7, 1, 3, count_include_pad=False)) / 25,
            torch.tensor(coords, dtype=torch.float32),
        ],
        1,
    )


def resize(batch, shape):
    return np.stack(
        [cv.resize(im, shape[::-1], interpolation=cv.INTER_AREA) for im in batch]
    )


@torch.random.fork_rng(devices=[])
def fit(data, cell, seed, steps=500):
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    net = nn.Sequential(
        nn.Conv2d(8, 16, 3, padding=1),
        nn.SiLU(),
        nn.Conv2d(16, 16, 3, padding=1),
        nn.SiLU(),
        nn.Conv2d(16, 16, 3, padding=2, dilation=2),
        nn.SiLU(),
        nn.Conv2d(16, 8, 3, padding=4, dilation=4),
        nn.SiLU(),
        nn.Conv2d(8, 1, 1),
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.004)
    centers = np.argwhere(cv.erode(cell.astype("B"), np.ones((17, 17), "B")))
    if not centers.size or min(cell.shape) < 48:
        return None
    loc = coordinates(cell)
    centers = np.clip(centers, 24, np.array(cell.shape) - 24)
    for _ in range(steps):
        crops = []
        coords = []
        labels = []
        for j in range(12):
            y, x = centers[rng.integers(len(centers))]
            crop = data[
                rng.integers(len(data)), y - 24 : y + 24, x - 24 : x + 24
            ].astype("f")
            mask = np.zeros((48, 48), "f")
            if j < 9:
                c = tuple(rng.integers(14, 35, 2))
                axes = tuple(rng.integers([4, 1], [19, 10]))
                cv.ellipse(mask, c, axes, int(rng.integers(180)), 0, 360, 1, -1)
                color = (
                    rng.uniform(0, 255, 3)
                    if j % 2
                    else rng.uniform(0, 255) + rng.normal(0, 9, 3)
                )
                noise = cv.resize(
                    rng.standard_normal((8, 8)).astype("f"), (48, 48)
                ) * rng.uniform(1, 32)
                alpha = cv.GaussianBlur(mask, (7, 7), rng.uniform(0.4, 1.3))[
                    ..., None
                ] * rng.uniform(0.65, 1)
                crop += alpha * ((color + noise[..., None]).clip(0, 255) - crop)
            coords.append(loc[:, y - 24 : y + 24, x - 24 : x + 24])
            crops.append(crop)
            labels.append(mask)
        pred = net(features(np.stack(crops), np.stack(coords)))[:, 0]
        loss = nn.functional.binary_cross_entropy_with_logits(
            pred, torch.tensor(np.stack(labels)), pos_weight=torch.tensor(3.0)
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net


def coordinates(cell):
    loc = np.indices(cell.shape, dtype="f")
    return (loc - loc[:, cell].mean(1)[:, None, None]) / loc[:, cell].std(1)[
        :, None, None
    ].clip(1)


def predict(model, data, cell):
    x, y, w, h = cv.boundingRect(cell.astype("B"))
    x0 = max(0, x - 10)
    y0 = max(0, y - 10)
    loc = coordinates(cell)
    out = np.zeros((len(data), *cell.shape), "f")
    with torch.no_grad():
        for i in range(0, len(data), 8):
            s = data[i : i + 8, y0 : y + h + 10, x0 : x + w + 10]
            out[i : i + 8, y0 : y + h + 10, x0 : x + w + 10] = (
                model(
                    features(
                        s,
                        np.repeat(
                            loc[None, :, y0 : y + h + 10, x0 : x + w + 10], len(s), 0
                        ),
                    )
                )[:, 0]
                .sigmoid()
                .numpy()
            )
    return out * cell


def components(score, inside):
    n, labels = cv.connectedComponents(((score > 0.5) & inside).astype("B"))
    strength = np.bincount(labels.ravel(), weights=score.ravel(), minlength=n)[1:]
    return strength, labels


def proposals(parts, cell, shape):
    # Downweight locations that often elicit warnings on intact material.
    normal = cv.GaussianBlur(parts[0].mean(0), (11, 11), 2)
    parts = [s / (1 + 20 * normal) for s in parts]
    inside = cv.erode(cell.astype("B"), np.ones((9, 9), "B")) > 0
    limit = max(
        components(s, inside)[0].max(initial=0) for scores in parts[:2] for s in scores
    )
    for i, s in enumerate(parts[2]):
        strength, labels = components(s, inside)
        ids = np.flatnonzero(strength > limit) + 1
        if not ids.size:
            continue
        _, outline = cv.connectedComponents(((s > 0.25) & cell).astype("B"))
        selected = np.unique(outline[np.isin(labels, ids)])
        mask = np.isin(outline, selected)
        yield i, cv.resize(mask.astype("B"), shape[::-1]) > 0


def review(images, group):
    train = images[0]
    cells = layout(group, train)
    if cells is None:
        return {}
    peaks = np.stack([inventory.peaks(im, group) for im in train])
    data = [resize(batch, cells.shape[1:]) for batch in images]
    changes = {}
    for cell in cells:
        if inventory.scale(peaks, cell) is not None:
            continue
        for column, seed in enumerate((42, 7)):
            model = fit(data[0], cell, seed)
            if model is None:
                continue
            parts = [predict(model, batch, cell) for batch in data]
            for i, mask in proposals(parts, cell, train.shape[1:3]):
                changes[i, column] = changes.get((i, column), False) | mask
    return changes

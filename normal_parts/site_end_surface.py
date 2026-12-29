"""Compare the surface of an automatically oriented end with healthy examples."""

import cv2 as cv
import numpy as np
import torch
from scipy.spatial import cKDTree
from torch import nn

from . import extent_dense, site_patch_palette

METHODS = ("template", "neighbors", "coating", "agreement", "margin")


def endpoint(patterns):
    widths = np.mean([p.sum(0) for p in patterns], axis=0)
    stop = int(np.argmin(np.diff(widths[: len(widths) // 4]))) + 1
    if stop < 3 or widths[stop] >= widths[:stop].mean():
        return None
    return stop


def observe(image, span):
    _, _, grids = extent_dense.observe(image, span.dense)
    views = np.stack(
        [
            cv.remap(image, g[:, :32].astype("f"), None, cv.INTER_LINEAR)
            for g in grids[:2]
        ]
    )
    return views, grids[:2]


def features(crop):
    b, g, r = cv.split(crop.astype("f"))
    z = np.stack([g, (r - b) * 4, (g - (r + b) * 0.5) * 6], 2)
    avg = cv.blur(z, (7, 7))
    std = np.sqrt(np.maximum(0, cv.blur(z * z, (7, 7)) - avg * avg))
    return np.dstack([avg, std])


def samples(views, stop):
    return np.stack([features(c)[6:-6:2, :stop:2] for c in views])


def fit(views, stop, seed):
    positive = samples(views, stop)
    rng = np.random.default_rng(seed)
    n = 600
    inp = views[rng.integers(len(views), size=n)]
    c = rng.uniform(40, 245, (n, 1, 1, 1)) + rng.normal(0, 12, (n, 1, 1, 3))
    mix = rng.uniform(0.25, 1, (n, 1, 1, 1))
    edit = np.clip(
        inp * (1 - mix)
        + (c + rng.normal(size=inp.shape) * rng.uniform(0, 20, (n, 1, 1, 1))) * mix,
        0,
        255,
    )
    altered = samples(edit, stop)
    mu = positive.mean((0, 1, 2))
    sd = positive.std((0, 1, 2)).clip(0.01)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        net = nn.Sequential(
            nn.Linear(6, 32), nn.SiLU(), nn.Linear(32, 32), nn.SiLU(), nn.Linear(32, 1)
        )
        opt = torch.optim.AdamW(net.parameters(), lr=0.005)
        groups = [
            torch.from_numpy(((d - mu) / sd).reshape(-1, 6))
            for d in [positive, altered]
        ]
        labels = torch.arange(1024).ge(512).float()
        for _ in range(500):
            batch = torch.cat([d[torch.randint(len(d), (512,))] for d in groups])
            loss = nn.functional.binary_cross_entropy_with_logits(
                net(batch).flatten(), labels
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
    tree = cKDTree(np.stack([features(c)[::3, ::3] for c in views]).reshape(-1, 6))
    return net.eval(), mu, sd, tree, stop


@torch.no_grad()
def scores(model, views):
    net, mu, sd, tree, stop = model
    a = samples(views, stop)
    score = net(torch.from_numpy((a - mu) / sd)).sigmoid().numpy().mean((1, 2, 3))
    dist = [
        cv.blur(tree.query(features(c)[::2, ::2])[0], (5, 5))[
            3:-3, : (stop + 1) // 2
        ].mean()
        for c in views
    ]
    return np.column_stack([dist, score])


def outline(grid, stop, shape, margin):
    # The aligned grid has twice the sampling stride along the object.
    corners = grid[[6, 6, -7, -7], [0, stop - 1, stop - 1, 0]]
    mask = np.zeros(shape, "B")
    cv.fillConvexPoly(mask, np.rint(corners).astype("i"), 1)
    if margin:
        kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (2 * margin + 1,) * 2)
        mask = cv.dilate(mask, kernel)
    return mask > 0


def compare(model, limits, views, grids, shape, margin):
    hit = scores(model, views) > limits
    masks = {}
    for key, selected in zip(
        METHODS[1:], (hit[:, 0], hit[:, 1], hit.all(1), hit.all(1)), strict=True
    ):
        if selected.any():
            masks[key] = np.logical_or.reduce(
                [
                    outline(g, model[-1], shape, margin if key == "margin" else 0)
                    for g in grids[selected]
                ]
            )
    return masks


def extend(root, previous, inventory, palette):
    from localization_metrics import load_mask

    from .data import load_normals, read

    result = {
        s: {key: list(rows["template"]) for key in METHODS}
        for s, rows in previous.items()
    }
    if not inventory:
        return result
    train = load_normals(root / "train/good")[::3]
    val = load_normals(root / "validation/good")
    paths = sorted(root.glob("test/*/*.png"))
    banks, limits, _ = palette
    for s, (_, span) in inventory.items():
        stop = endpoint(span.dense[-1])
        if stop is None:
            continue
        model = fit(np.vstack([observe(im, span)[0] for im in train]), stop, s)
        threshold = scores(model, np.vstack([observe(im, span)[0] for im in val])).max(
            0
        )
        margin = round(span.dense[3] / 3)
        records = result[s]
        for i, (path, row) in enumerate(zip(paths, records["template"], strict=True)):
            if row[2] > span.dense[3] ** 2 * 4:
                continue
            image = read(path)
            shape = image.shape[:2]
            masks = compare(model, threshold, *observe(image, span), shape, margin)
            if (
                not masks
                or site_patch_palette.peak(
                    site_patch_palette.fields(banks, image), 2 * limits
                )
                is not None
            ):
                continue
            target = (
                np.zeros(shape, bool)
                if row[0]
                else load_mask(root, path.parent.name, path, shape)
            )
            for key, mask in masks.items():
                records[key][i] = (*row[:2], mask.sum(), row[3], (mask & target).sum())
    return result

"""Refine broad warnings using independently matched component surfaces."""

import cv2 as cv
import numpy as np
import torch
from scipy.spatial import cKDTree
from torch import nn

from . import site_pitch as pitch
from .site_color_review import area_budget
from .site_end_surface import features

METHODS = ("joined_extent", "pitch_only", "neighbors", "joint", "learned")


def views(im, span):
    record = pitch.observe(im, span.dense)
    for crop, grid in pitch.patches(im, record, span, independent=True):
        result = pitch.recenter(crop)
        if result is not None and pitch.supported(result[1]):
            yield *result, grid


def reference(crops):
    return cKDTree(np.vstack([features(p)[::3, ::3].reshape(-1, 6) for p in crops]))


def fields(model, tree, p):
    score = pitch.response(model.net, p, model.period)
    distance = cv.blur(tree.query(features(p)[::2, ::2])[0], (7, 5))
    distance = cv.resize(distance, p.shape[1::-1])[4:-4, 7:-7]
    return np.dstack([score, distance]).astype("f")


def strength(field):
    return float((field[:, :, 0] * field[:, :, 1]).mean())


def inputs(field):
    score, dist = cv.split(field)
    x = np.dstack([score, np.log1p(dist), score * dist / 10])
    return np.dstack([x, x / np.maximum(x.max((0, 1)), 0.01)])


def fit(model, tree, crops, seed):
    rng = np.random.default_rng(seed)
    rows = []
    for _ in range(240):
        crop = crops[rng.integers(len(crops))]
        h, w = crop.shape[:2]
        y, x = np.mgrid[:h, :w]
        dx = (x - rng.uniform(0, w)) / rng.uniform(8, 35)
        dy = (y - rng.uniform(5, h - 5)) / rng.uniform(5, 22)
        target = dx**2 + dy**2 <= 1
        alpha = cv.GaussianBlur(target.astype("f"), (5, 5), 1) * rng.uniform(0.4, 1.0)
        color = rng.uniform(20, 245) + rng.normal(0, 20, 3)
        changed = np.clip(crop + (color - crop) * alpha[..., None], 0, 255).astype("B")
        field = fields(model, tree, changed)
        sample = np.dstack([inputs(field), target[4:-4, 7:-7]]).reshape(-1, 7)
        rows.append(sample[rng.integers(len(sample), size=384)])
    samples = torch.from_numpy(np.vstack(rows))
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        network = nn.Sequential(nn.Linear(6, 16), nn.SiLU(), nn.Linear(16, 1))
        opt = torch.optim.AdamW(network.parameters(), lr=0.01)
        for _ in range(400):
            batch = samples[torch.randint(len(samples), (512,))]
            loss = nn.functional.binary_cross_entropy_with_logits(
                network(batch[:, :6]).flatten(), batch[:, 6]
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
    return network.eval()


@torch.no_grad()
def outlines(shape, field, coords, grid, network):
    score, dist = cv.split(field)
    learned = network(torch.from_numpy(inputs(field))).sigmoid().numpy()[:, :, 0]

    def mask(values, limit):
        return pitch.project(shape, grid, coords, values, limit)

    joint = score * dist
    return {
        "pitch_only": mask(score, 0.4),
        "neighbors": mask(dist, 0.5 * dist.max()),
        "joint": mask(joint, 0.25 * joint.max()),
        "learned": mask(learned, 0.5),
    }


def learn(model, train, val, seed):
    crops = [p for im in train[::3] for p, _, _ in views(im, model.span)]
    if not crops:
        return None
    tree = reference(crops)
    normal = [
        strength(fields(model, tree, p))
        for im in val
        for p, _, _ in views(im, model.span)
    ]
    if not normal:
        return None
    return tree, max(normal), fit(model, tree, crops, seed)


def predict(model, trained, image):
    tree, limit, network = trained
    best = {}
    for crop, coords, grid in views(image, model.span):
        field = fields(model, tree, crop)
        score = strength(field)
        if score > limit:
            limit = score
            best = outlines(image.shape[:2], field, coords, grid, network)
    return best


def extend(root, previous, models):
    from localization_metrics import load_mask

    from .data import load_normals, read

    result = {
        s: {key: list(rows["joined_extent"]) for key in METHODS}
        for s, rows in previous.items()
    }
    if not models:
        return result
    paths = sorted(root.glob("test/*/*.png"))
    train = load_normals(root / "train/good")
    val = load_normals(root / "validation/good")
    for s, model in models.items():
        trained = learn(model, train, val, s)
        if trained is None:
            continue
        records = result[s]
        budget = area_budget(model.span)
        for i, (path, row) in enumerate(
            zip(paths, records["joined_extent"], strict=True)
        ):
            if not budget / 2 < row[2] <= budget:
                continue
            image = read(path)
            masks = predict(model, trained, image)
            if not masks:
                continue
            target = (
                np.zeros(image.shape[:2], bool)
                if row[0]
                else load_mask(root, path.parent.name, path, image.shape[:2])
            )
            for key, mask in masks.items():
                area = mask.sum()
                if 0 < area < row[2]:
                    records[key][i] = (*row[:2], area, row[3], (mask & target).sum())
    return result

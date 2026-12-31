"""Look for small surface damage in repeated items with sufficient native detail."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from . import site_depression as dep
from . import site_set_completion as sets
from .data import load_normals, read
from .logical_scan_check import count
from .pose_shortfall import SEEDS
from .role_vacancy_check import GROUPS


def resolved(shape, grid, radius):
    return (
        min(h / g for h, g in zip(shape, grid, strict=True)) * 2 * radius
        >= dep.injury.SIDE
    )


def discover(train, group=None):
    if group is None:
        group = sets.discover(train)
    cells = dep.depth.layout(group, train) if group is not None else None
    if cells is None:
        return
    points = np.stack([dep.depth.inventory.peaks(im, group) for im in train])
    for cell in cells:
        params = dep.depth.inventory.scale(points, cell)
        if params and resolved(train.shape[1:3], cell.shape, params[1]):
            yield cell, params


def crops(images, cell, params):
    frames = dep.depth.crops(images, cell, params)[1]
    return dep.views(images, frames), frames


def evidence(net, bank, n, reference):
    scores = dep.fields(net, bank, n)
    diagonal = dep.fields(net, bank, n, True)
    query, indices = dep.peaks(scores, bank)
    other = np.array([dep.injury.strongest(z)[0] for z in diagonal])
    adjusted = dep.adjusted(reference, query, other)
    aligned = np.array(
        [cv.blur(diagonal[i, o], (3, 3))[y, x] for i, (o, y, x) in enumerate(indices)]
    )
    return (
        np.column_stack([adjusted, query[:, 0], aligned, (query[:, 0] + aligned) / 2]),
        scores,
        indices,
    )


def learn(root, seed):
    train = load_normals(root / "train/good")
    models = []
    for cell, params in discover(train):
        bank, frames = crops(train, cell, params)
        val, vframes = crops(load_normals(root / "validation/good"), cell, params)
        if not (np.isfinite(frames).all() and np.isfinite(vframes).all()):
            continue
        net = dep.injury.fit(bank, seed, corrupt=dep.depression)
        reference = dep.peaks(dep.fields(net, bank, params[0]), bank)[0]
        limit = evidence(net, val, params[0], reference)[0].max(0)
        models.append((cell, params, net, reference, limit))
    return models


def decisions(values, limits):
    view, color, peak, aligned, average = values > limits
    return (peak, view, view and color, average, peak and aligned)


def proposals(images, models):
    outputs = [{} for _ in images]
    for cell, params, net, reference, limit in models:
        bank, frames = crops(images, cell, params)
        values, scores, indices = evidence(net, bank, params[0], reference)
        for i, v in enumerate(values):
            flags = decisions(v, limit)
            if not any(flags) or not np.isfinite(frames[i]).all():
                continue
            mask = dep.outline(scores[i], indices[i], frames[i], images.shape[1:3])
            if mask.any():
                for j, ok in enumerate(flags):
                    if ok:
                        outputs[i][j] = outputs[i].get(j, False) | mask
    return outputs


def collect(root, models):
    if not models:
        return None
    paths = [
        p for group in GROUPS for p in sorted((root / "test" / group).glob("*.png"))
    ]
    rows = {}
    for offset in range(0, len(paths), 32):
        batch = paths[offset : offset + 32]
        images = np.stack([read(p) for p in batch])
        for p, masks in zip(batch, proposals(images, models), strict=True):
            if masks:
                shape = images.shape[1:3]
                group = p.parent.name
                truth = (
                    np.zeros(shape, bool)
                    if group == "good"
                    else load_mask(root, group, p, shape)
                )
                rows[group + "/" + p.stem] = [
                    count(masks[j], truth) if j in masks else None for j in range(5)
                ]
    return {
        "models": [[*params, limit.tolist()] for _, params, _, _, limit in models],
        "test": rows,
    }


def inspector(root, seed):
    if seed not in SEEDS:
        raise ValueError("Unknown starting seed")
    models = [learn(root, seed)]
    if models[0]:
        models.extend(learn(root, s) for s in SEEDS if s != seed)

    def predict(image, previous):
        if previous.any():
            return previous
        for model in models:
            masks = proposals(image[None], model)[0]
            if 2 in masks:
                return masks[2]
        return previous

    return predict


def record(roots):
    outputs = {s: {} for s in SEEDS}
    for root in roots:
        models = learn(root, SEEDS[0])
        for i, s in enumerate(SEEDS):
            if i and models:
                models = learn(root, s)
            outputs[s][root.name] = collect(root, models)
    return outputs


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    roots = parser.parse_args().roots
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    print(json.dumps(record(roots), separators=(",", ":"), allow_nan=False))

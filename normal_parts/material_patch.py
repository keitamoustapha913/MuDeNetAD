"""Locate persistent changes of local texture within discovered materials."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from . import material_regions as regions
from . import site_item_density as density
from .data import read
from .logical_scan_check import count
from .pose_shortfall import SEEDS
from .role_vacancy_check import GROUPS


def features(image):
    im = cv.resize(image, None, fx=0.5, fy=0.5, interpolation=cv.INTER_AREA).astype("f")
    g = cv.cvtColor(im, cv.COLOR_BGR2GRAY)
    v = np.dstack(
        [
            g,
            im[:, :, 2] - im[:, :, 1],
            im[:, :, 1] - im[:, :, 0],
            abs(g - cv.blur(g, (3, 3))),
            abs(g - cv.blur(g, (9, 9))),
        ]
    )
    out = []
    for r in (9, 21):
        avg = cv.blur(v, (r, r))
        std = np.sqrt(np.maximum(cv.blur(v * v, (r, r)) - avg * avg, 0))
        out.extend([avg[2::4, 2::4], std[2::4, 2::4, :4]])
    return np.concatenate(out, 2)


@torch.no_grad()
def response(values, region, models):
    x = torch.from_numpy(values[region])
    scores = torch.stack([net((x - mu) / sd) for net, mu, sd in models])
    field = np.zeros(region.shape, "f")
    field[region] = scores.mean(0).numpy()
    return cv.blur(field, (7, 7))


def learn(root):
    paths = sorted((root / "train/good").glob("*.png"))
    train = [read(p) for p in paths]
    valid = (read(p) for p in sorted((root / "validation/good").glob("*.png")))
    return learn_images(train, valid)


def learn_images(train, valid):
    labels = regions.discover(
        np.stack([regions.features(regions.thumbnail(im)) for im in train])
    )
    if labels is None:
        return None
    bank = np.stack([features(im) for im in train])
    grid = cv.resize(
        labels.astype("B"), bank.shape[1:3][::-1], interpolation=cv.INTER_NEAREST
    )
    val = [features(im) for im in valid]
    parts = []
    for j in range(1, labels.max() + 1):
        region = grid == j
        if not region.any():
            continue
        samples = bank[:, region, :].copy()
        models = [density.fit(samples, s, steps=600) for s in SEEDS]
        limit = max(float(response(v, region, models).max()) for v in val)
        parts.append((region, models, limit))
    return parts


def candidates(image, score, region):
    def resize(m):
        return (
            cv.resize(m.astype("B"), image.shape[1::-1], interpolation=cv.INTER_NEAREST)
            > 0
        )

    _, lab = cv.connectedComponents((score > 0.3 * score.max()).astype("B"))
    rough = resize(lab == lab.flat[score.argmax()])
    v = image.astype("f")
    avg = cv.blur(v, (21, 21))
    x = np.dstack([avg, np.sqrt(np.maximum(cv.blur(v * v, (21, 21)) - avg * avg, 0))])
    sample = x[rough]
    d = np.log1p(
        np.linalg.norm((x - sample.mean(0)) / sample.std(0).clip(min=1), axis=2)
    )
    support = resize(region)
    z = np.clip(d * 32, 0, 255).astype("B")
    t = cv.threshold(z[support], 0, 1, cv.THRESH_OTSU)[0]
    _, cc = cv.connectedComponents(np.uint8(d * 32 <= t))
    votes = np.bincount(cc[rough])
    votes[0] = 0
    grown = cc == votes.argmax() if votes.max() else rough
    return rough, grown, support


def outlines(image, score, region):
    rough, grown, support = candidates(image, score, region)
    return rough, grown, grown if grown.sum() * 2 < support.sum() else rough


def proposals(image, parts, *, guarded=True):
    x = features(image)
    winner = None
    best = 0
    for region, models, limit in parts:
        score = response(x, region, models)
        excess = float(score.max()) - max(0, limit)
        if excess > best:
            best = excess
            winner = score, region
    if winner is not None:
        if guarded:
            return best, outlines(image, *winner)
        return best, candidates(image, *winner)[:2]
    return None


def inspector(root):
    parts = learn(root)

    def predict(image, previous):
        if previous.any() or not parts:
            return previous
        result = proposals(image, parts)
        return previous if result is None else result[1][-1]

    return predict


def record(root):
    parts = learn(root)
    if not parts:
        return None
    test = {}
    for group in GROUPS:
        for path in sorted((root / "test" / group).glob("*.png")):
            image = read(path)
            row = proposals(image, parts)
            if row is None:
                continue
            excess, masks = row
            truth = (
                np.zeros(image.shape[:2], bool)
                if group == "good"
                else load_mask(root, group, path, image.shape[:2])
            )
            test[group + "/" + path.stem] = [excess, *[count(m, truth) for m in masks]]
    return {"limits": [p[-1] for p in parts], "test": test}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    roots = parser.parse_args().roots
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    print(
        json.dumps(
            {r.name: record(r) for r in roots}, separators=(",", ":"), allow_nan=False
        )
    )

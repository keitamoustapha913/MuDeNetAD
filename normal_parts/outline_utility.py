"""Estimate the value of local color outlines on edited healthy photos."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from . import change_regions, remaining_regions, surface_choice, surface_indent
from .data import load_normals

SEEDS = range(32)


def edit(im, center, mode, rng):
    y, x = np.clip(center, 48, np.array(im.shape[:2]) - 48)
    patch = im[y - 48 : y + 48, x - 48 : x + 48]
    if mode < 2:
        alter = surface_choice.split if mode == 0 else surface_indent.damage
        changed, target = alter(patch, patch, rng)
        return changed, target > 0.5
    i, j = rng.integers(np.array(im.shape[:2]) - 95)
    fill = im[i : i + 96, j : j + 96].astype("f")
    if mode == 3:
        fill[:] = rng.uniform(0, 255, 3)
    target = np.zeros((96, 96), "f")
    axes = (int(rng.integers(10, 36)), int(rng.integers(3, 24)))
    cv.ellipse(target, (48, 48), axes, rng.uniform(0, 180), 0, 360, 1, -1)
    alpha = cv.GaussianBlur(target, (5, 5), 1)[..., None]
    return np.uint8(patch * (1 - alpha) + fill * alpha), target > 0.5


def dice(mask, truth):
    return 200 * float((mask & truth).sum()) / (mask.sum() + truth.sum())


def trial(validation, locations, hist, n, seed):
    rng = np.random.default_rng(seed)
    scores = []
    for im in validation:
        for mode in range(4):
            center = locations[rng.integers(len(locations))]
            changed, truth = edit(im, center, mode, rng)
            if not truth.any():
                raise ValueError("Empty synthetic edit")
            # Model the detector's 11-sample box filter at a stride of three.
            response = cv.blur(truth.astype("f"), (33, 33))
            rough = response > 0.3 * response.max()
            refined = remaining_regions.outline(changed, rough, hist, n)
            scores.append([dice(rough, truth), dice(refined, truth)])
    return np.array(scores).reshape(len(validation), 4, 2)


def summarize(scores):
    if (
        scores.ndim != 4
        or scores.shape[2:] != (4, 2)
        or not scores.size
        or not np.isfinite(scores).all()
    ):
        raise ValueError("Invalid validation scores")
    gain = scores[..., 1] - scores[..., 0]
    by_photo = gain.mean((0, 2))
    rng = np.random.default_rng(42)
    boot = rng.choice(by_photo, size=(5000, len(by_photo))).mean(1)
    return {
        "mean": scores.mean((0, 1, 2)).tolist(),
        "by_mode": scores.mean((0, 1)).tolist(),
        "by_seed": gain.mean((1, 2)).tolist(),
        "by_photo": by_photo.tolist(),
        "interval": np.percentile(boot, [2.5, 97.5]).tolist(),
    }


def accept(stats):
    return np.mean(stats["by_photo"]) > 0


def assess(root):
    train = load_normals(root / "train/good")
    masks = change_regions.stable(train)
    winner, _, _ = surface_choice.choose(train, masks, 42)
    validation = load_normals(root / "validation/good")
    sample = train[::3]
    for i, mask in enumerate(masks):
        if i == winner:
            continue
        locations = np.argwhere(mask)
        hist = remaining_regions.histogram(sample, mask)
        scores = np.stack(
            [trial(validation, locations, hist, len(sample), s) for s in SEEDS]
        )
        yield summarize(scores), sample, validation, mask


def learn(root):
    trained = []
    stats = []
    for summary, sample, validation, mask in assess(root):
        stats.append(summary)
        if accept(summary):
            model = remaining_regions.fit(sample, validation, mask)
            if model is not None:
                trained.append(model)
    return stats, trained


def inspector(root):
    _, trained = learn(root)
    return remaining_regions.predictor(trained)


def record(root):
    stats, trained = learn(root)
    return {"validation": stats, "selected": remaining_regions.collect(root, trained)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    print(
        json.dumps(
            {r.name: record(r) for r in parser.parse_args().roots},
            allow_nan=False,
            separators=(",", ":"),
        )
    )

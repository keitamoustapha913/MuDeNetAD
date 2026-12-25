"""Measure edge localization on new synthetic curves in held-out normal views."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from .data import load_normals
from .edge_repair import EdgeRepair, features, gray


def curve(image, rng):
    """Use an arc with constant curvature instead of the two training segments."""
    h, w = image.shape[:2]
    x, y = rng.integers([40, 40], [w - 40, h - 40])
    r = int(rng.integers(10, 30))
    angle = float(rng.uniform(0, 360))
    mask = np.zeros((h, w), "uint8")
    cv.ellipse(mask, (int(x), int(y)), (r, r), angle, 0, 90, 255, 2, cv.LINE_AA)
    opacity = cv.GaussianBlur(mask.astype("f") / 255, (5, 5), 0.8)
    change = rng.choice([-1, 1]) * rng.uniform(55, 120)
    return np.uint8((image + change * opacity[..., None]).clip(0, 255)), mask > 127


@torch.no_grad()
def evidence(model, image):
    """Ablation that pools positive network logits with local edge evidence."""
    x = features(gray(image), model.mean, model.scale)
    logits = model.net(torch.from_numpy(x[None]))[0, 0].numpy()
    pooled = cv.blur(np.maximum(logits, 0) * x[0].clip(0, 10), (9, 9))
    pooled[:8] = pooled[-8:] = pooled[:, :8] = pooled[:, -8:] = -np.inf
    return pooled, logits


def masks(model, image, limit):
    score = model.score(gray(image))
    peaks = score > model.limit
    _, labels = cv.connectedComponents(np.uint8(score > model.limit / 2))
    grown = np.isin(labels, np.unique(labels[peaks]))
    learned = model.predict(image)
    pooled, logits = evidence(model, image)
    near = cv.dilate(np.uint8(pooled > limit), np.ones((13, 13), "uint8"))
    joint = (near > 0) & (cv.dilate(logits, np.ones((3, 3), "uint8")) > -1)
    return {
        "pooled_evidence": cv.resize(
            np.uint8(joint), image.shape[1::-1], interpolation=cv.INTER_NEAREST
        )
        > 0,
        "peaks": peaks.repeat(2, 0).repeat(2, 1)[: image.shape[0], : image.shape[1]],
        "grown": grown.repeat(2, 0).repeat(2, 1)[: image.shape[0], : image.shape[1]],
        "network": learned > 0
        if learned is not None
        else np.zeros(image.shape[:2], bool),
    }


def audit(root, seed):
    train = load_normals(root / "train/good")
    validation = load_normals(root / "validation/good")
    model = EdgeRepair.learn(train, validation[::2], seed)
    if model is None:
        raise ValueError("Insufficient variation for edge calibration")
    limit = 1.5 * max(
        evidence(model, im)[0].max()
        for subset in (train[1::5], validation[::2])
        for im in subset
    )
    rng = np.random.default_rng(2026)
    outcomes = {}
    clean = {}
    for image in validation[1::2]:
        for name, result in masks(model, image, limit).items():
            clean[name] = clean.get(name, 0) + int(result.any())
        for _ in range(8):
            edited, truth = curve(image, rng)
            for name, result in masks(model, edited, limit).items():
                dice = 2 * (result & truth).sum() / (result.sum() + truth.sum())
                outcomes.setdefault(name, []).append(dice)
    return {
        name: {
            "cases": len(values),
            "hits": int(np.count_nonzero(values)),
            "mean_dice": float(np.mean(values)),
            "clean_images": len(validation[1::2]),
            "false_alarms": clean[name],
        }
        for name, values in outcomes.items()
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    cv.setNumThreads(1)
    torch.set_num_threads(2)
    print(json.dumps(audit(args.root, args.seed)))

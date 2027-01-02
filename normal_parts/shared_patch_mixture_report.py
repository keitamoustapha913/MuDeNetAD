"""Paired, stand-alone physical defect localization experiment."""

import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .data import read
from .shared_patch_mixture import features, scores, train


def measure(field, truth, cutoff):
    score = cv.resize(field, truth.shape[::-1])
    mask = score > cutoff
    peak = bool(truth.flat[score.argmax()])
    return truth.sum(), mask.sum(), (mask & truth).sum(), peak


def summarize(rows):
    a, p, h, peak = np.asarray(rows).T
    damaged = a > 0
    return (
        damaged.sum(),
        (~damaged).sum(),
        peak.sum(),
        (h > 0).sum(),
        (p[~damaged] > 0).sum(),
        f"{200 * h.sum() / (a.sum() + p.sum()):.3f}",
        f"{np.mean(200 * h[damaged] / (a[damaged] + p[damaged])):.3f}",
    )


def run(root, seed):
    paths = sorted(root.glob("train/good/*.png"))[:96]
    x = torch.from_numpy(
        np.concatenate([features(read(p)).reshape(-1, 23) for p in paths])
    )
    nets = [train(x, seed, mode) for mode in (False, True)]
    del x
    limits = np.max(
        [
            scores(nets, read(p)).max((1, 2))
            for p in sorted(root.glob("validation/good/*.png"))
        ],
        axis=0,
    )
    rows = [[], []]
    for label in ("good", "structural_anomalies"):
        for path in sorted((root / "test" / label).glob("*.png")):
            image = read(path)
            truth = (
                np.zeros(image.shape[:2], bool)
                if label == "good"
                else load_mask(root, label, path, image.shape[:2])
            )
            for group, field, limit in zip(
                rows, scores(nets, image), limits, strict=True
            ):
                group.append(measure(field, truth, limit))
    for name, group in zip(("shuffle", "mixture"), rows, strict=True):
        print(seed, root.name, name, *summarize(group), flush=True)


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    for path in sys.argv[2:]:
        run(Path(path), int(sys.argv[1]))

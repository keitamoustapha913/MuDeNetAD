"""Recompute the preceding masks or check a saved replay against archived results."""

import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .data import read
from .shared_chroma_context import Previous, Review
from .shared_pigment_report import recount
from .shared_texture_consistency_report import add


def compare(root, seed, check, predict, expected):
    rows = {}
    for path in sorted(root.glob("test/*/*.png")):
        image = read(path)
        prior = predict(path, image)
        results = check.options(image, prior)
        label = path.parent.name
        truth = (
            np.zeros_like(prior)
            if label == "good"
            else load_mask(root, label, path, image.shape[:2])
        )
        add(rows, label, truth, results)
    if recount(rows["prior"]) != expected:
        raise ValueError(f"Prior scores changed for {root.name}")
    for name, row in rows.items():
        avg = np.mean(
            [
                200 * h / (a + p)
                for label, a, h, p in row
                if label == "structural_anomalies"
            ]
        )
        yield f"{seed} {root.name} {name} {recount(row)} {avg:.3f}"


def run(roots, seed):
    baseline = {
        r[1]: " ".join(r[3:9])
        for r in (
            line.split()
            for line in Path(f"shared_thread_extent_{seed}.txt")
            .read_text()
            .splitlines()
        )
        if r[2] in ("joint", "unchanged")
    }
    if len(roots) != 5 or baseline.keys() != {r.name for r in roots}:
        raise ValueError("Provide the five product roots in evaluation order")
    paths = [sorted(root.glob("train/good/*.png")) for root in roots]
    banks = [np.stack([read(p) for p in group[:96]]) for group in paths]
    for j, root in enumerate(roots):
        valid = np.stack([read(p) for p in sorted(root.glob("validation/good/*.png"))])
        check = Review.learn(banks[j], calibration(valid, paths[j][96:]), seed)
        expected = baseline[root.name]
        # All existing nonempty predictions are immutable. If every damaged
        # photo was hit and all healthy photos were blank, only healthy
        # photos could change. Check those exhaustively before carrying over.
        values = expected.split()
        counts = [
            len(list((root / "test" / label).glob("*.png")))
            for label in ("logical_anomalies", "structural_anomalies")
        ]
        if counts == [int(values[1]), int(values[3])] and int(values[5]) == 0:
            healthy = sorted(root.glob("test/good/*.png"))
            if healthy and all(blank(check, read(p)) for p in healthy):
                yield f"{seed} {root.name} unchanged {expected}"
                continue
        model = Previous.learn(
            [x for i, x in enumerate(banks) if i != j], banks[j], valid, seed
        )
        yield from compare(
            root,
            seed,
            check,
            lambda _, image, model=model: model.predict(image),
            expected,
        )


def calibration(valid, extra):
    yield from map(read, extra)
    yield from valid


def blank(check, image):
    prior = np.zeros(image.shape[:2], bool)
    return not check.options(image, prior)["color"].any()


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    for line in run(list(map(Path, sys.argv[2:])), int(sys.argv[1])):
        print(line, flush=True)

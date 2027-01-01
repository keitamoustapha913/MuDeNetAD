"""Compare print and color reviews across all five products."""

import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .data import read
from .shared_contrast import Review
from .shared_exterior import Inspector
from .shared_pigment_report import recount
from .shared_placements import Placements
from .shared_variants import Variants


def run(roots, seed):
    if len(roots) != 5 or len({p.resolve() for p in roots}) != 5:
        raise ValueError("Provide five distinct roots")

    baseline = {
        row[1]: " ".join(row[4:10])
        for row in (
            line.split()
            for line in Path(f"shared_exterior_{seed}.txt").read_text().splitlines()
        )
        if row[2] in ("complete", "unchanged")
    }
    if baseline.keys() != {root.name for root in roots}:
        raise ValueError("Unexpected product list")
    images = [
        np.stack([read(p) for p in sorted((root / "train/good").glob("*.png"))[:96]])
        for root in roots
    ]
    for j, root in enumerate(roots):
        valid = np.stack(
            [read(p) for p in sorted((root / "validation/good").glob("*.png"))]
        )

        variants = Variants.learn(images[j], valid, seed)
        placements = Placements.learn(variants, images[j], valid, seed)
        if placements is None:
            yield f"{seed} {root.name} unchanged 0 {baseline[root.name]}"
            continue
        model = Inspector.learn(
            [x for i, x in enumerate(images) if i != j], images[j], valid, seed
        )
        detector = Review.from_base(model)
        if detector is None:
            yield f"{seed} {root.name} unchanged 0 {baseline[root.name]}"
            continue
        count = len(detector.imprint.refs)
        rows = {key: [] for key in ("prior", "print", "color", "complete")}
        for path in sorted((root / "test").glob("*/*.png")):
            image = read(path)
            prior = model.predict(image)
            masks = detector.options(image, prior)
            g = path.parent.name
            truth = (
                load_mask(root, g, path, image.shape[:2])
                if g != "good"
                else np.zeros(image.shape[:2], bool)
            )
            for key, mask in masks.items():
                rows[key].append((g, truth.sum(), (mask & truth).sum(), mask.sum()))
        if recount(rows["prior"]) != baseline[root.name]:
            raise ValueError((root.name, recount(rows["prior"]), baseline[root.name]))
        for key, row in rows.items():
            means = [
                np.mean([200 * h / (a + p) for label, a, h, p in row if label == kind])
                for kind in ("logical_anomalies", "structural_anomalies")
            ]
            yield f"{seed} {root.name} {key} {count} {recount(row)} {means[0]:.3f} {means[1]:.3f}"


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    mode, seed, *paths = sys.argv[1:]
    path = Path(f"shared_contrast_{int(seed)}.txt")
    lines = []
    for line in run(list(map(Path, paths)), int(seed)):
        print(line, flush=True)
        lines.append(line)
    result = "\n".join(lines) + "\n"
    if mode == "write":
        path.write_text(result)
    elif mode != "verify" or result != path.read_text():
        raise ValueError("Expected verify with matching results or write")

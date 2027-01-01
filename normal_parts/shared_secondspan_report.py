"""Measure normal-only adaptation on each product with residual texture evidence."""

import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from . import shared_enclosure as region
from .data import read
from .shared_extras import Extras
from .shared_lengths import Lengths
from .shared_pigment_report import recount
from .shared_roaming import Moving, RelationalInspector
from .shared_secondspan import Remainder
from .shared_subtypes import Subtypes


def run(roots, seed):
    if len(roots) != 5 or len({p.resolve() for p in roots}) != 5:
        raise ValueError("Provide five distinct roots")
    baseline = {
        row[1]: " ".join(row[4:10])
        for row in (
            line.split()
            for line in Path(f"shared_lengths_{seed}.txt").read_text().splitlines()
        )
        if row[2] in ("unchanged", "geometry")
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
        model = Moving.learn(images[j], valid, seed)
        types = Subtypes.learn(model, images[j], valid, seed)
        extras = Extras.learn(types, images[j])
        area = region.discover(model, images[j], valid)
        lengths = Lengths.learn(extras, area, images[j], valid, seed)
        check = Remainder.learn(lengths, images[j], valid, seed)
        if check is None:
            yield f"{seed} {root.name} unchanged 0 {baseline[root.name]}"
            continue
        base = RelationalInspector.learn(
            [x for i, x in enumerate(images) if i != j], images[j], valid, seed
        )
        yield f"{seed} {root.name} floors " + " ".join(f"{v:.3f}" for v in check.floors)
        keys = ("total", "unmasked", "minimum", "half", "third")
        rows = {key: [] for key in ("prior", *keys)}
        for path in sorted((root / "test").glob("*/*.png")):
            image = read(path)
            prior = base.predict(image) | extras.predict(image) | lengths.predict(image)
            if model.predict(image).any() or types.predict(image).any():
                prior |= (
                    cv.resize(area, image.shape[1::-1], interpolation=cv.INTER_NEAREST)
                    > 0
                )
            masks = {
                "prior": prior,
                **{
                    key: prior | m
                    for key, m in zip(keys, check.options(image), strict=True)
                },
            }
            g = path.parent.name
            truth = (
                load_mask(root, g, path, image.shape[:2])
                if g != "good"
                else np.zeros(image.shape[:2], bool)
            )
            for key, mask in masks.items():
                rows[key].append((g, truth.sum(), (mask & truth).sum(), mask.sum()))
        if recount(rows["prior"]) != baseline[root.name]:
            raise ValueError("Previous baseline changed")
        for key, row in rows.items():
            means = [
                np.mean([200 * h / (a + p) for label, a, h, p in row if label == kind])
                for kind in ("logical_anomalies", "structural_anomalies")
            ]
            yield f"{seed} {root.name} {key} {model.count} {recount(row)} {means[0]:.3f} {means[1]:.3f}"


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    mode, seed, *paths = sys.argv[1:]
    path = Path(f"shared_secondspan_{int(seed)}.txt")
    lines = []
    for line in run(list(map(Path, paths)), int(seed)):
        print(line, flush=True)
        lines.append(line)
    result = "\n".join(lines) + "\n"
    if mode == "write":
        path.write_text(result)
    elif mode != "verify" or result != path.read_text():
        raise ValueError("Expected verify with matching results or write")

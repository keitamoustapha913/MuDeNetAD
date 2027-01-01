"""Test discovery on every product and recount masks on qualifying layouts."""

import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from . import shared_atlas as at
from .data import read
from .shared_pigment import Detail, sample
from .shared_pigment_report import grid, recount
from .shared_territories import Territories


def evaluate(root, layouts, detail):
    rows = {}
    for path in sorted((root / "test").glob("*/*.png")):
        image = read(path)
        opts = dict(detail.options(image))
        masks = {}
        for key, layout in layouts.items():
            if layout is None:
                continue
            base = layout.predict(image)
            masks[key] = base | opts.get("network", False)
            if key == "neural":
                masks["alone"] = base
                masks["empty"] = layout.predict(image, False) | opts.get(
                    "network", False
                )
        g = path.parent.name
        truth = (
            load_mask(root, g, path, image.shape[:2])
            if g != "good"
            else np.zeros(image.shape[:2], bool)
        )
        for key, m in masks.items():
            rows.setdefault(key, []).append(
                (g, truth.sum(), (m & truth).sum(), m.sum())
            )
    return {key: recount(results) for key, results in rows.items()}


def run(roots, seed):
    if len(roots) != 5 or len({p.resolve() for p in roots}) != 5:
        raise ValueError("Provide five distinct roots")
    baseline = {
        r[1]: " ".join(r[3:])
        for r in [
            line.split()
            for line in Path(f"shared_pigment_{seed}.txt").read_text().splitlines()
        ]
        if r[2] == "combined"
    }
    if baseline.keys() != {root.name for root in roots}:
        raise ValueError("Check prior product list")
    images = [
        np.stack([read(p) for p in sorted((root / "train/good").glob("*.png"))[:96]])
        for root in roots
    ]
    banks = [grid(ims) for ims in images]
    samples = [sample(ims, seed) for ims in images]
    for j, root in enumerate(roots):
        valid = np.stack(
            [read(p) for p in sorted((root / "validation/good").glob("*.png"))]
        )
        sources = [x for i, x in enumerate(banks) if i != j]
        layouts = {}
        for label, model in [
            ("neural", at.train(sources, seed)),
            ("cluster", at.clusters(sources, seed)),
            ("shuffle", at.train(sources, seed, shuffle=True)),
        ]:
            layouts[label] = Territories.learn(model, images[j], valid)
        results = {}
        if any(layouts.values()):
            detail = Detail.learn(
                [x for i, x in enumerate(samples) if i != j], images[j], valid, seed
            )
            results = evaluate(root, layouts, detail)
        for label in ("neural", "cluster", "shuffle", "alone", "empty"):
            layout = layouts.get(label, layouts["neural"])
            count = layout.count if layout else 0
            yield f"{seed} {root.name} {label} {count} {results.get(label, baseline[root.name])}"


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    mode, seed, *paths = sys.argv[1:]
    path = Path(f"shared_territories_{int(seed)}.txt")
    lines = []
    for line in run(list(map(Path, paths)), int(seed)):
        print(line, flush=True)
        lines.append(line)
    result = "\n".join(lines) + "\n"
    if mode == "write":
        path.write_text(result)
    elif mode != "verify" or result != path.read_text():
        raise ValueError("Expected verify with matching results or write")

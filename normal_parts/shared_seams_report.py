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
from .shared_seams import Seams
from .shared_territories import Territories


def evaluate(root, layout, detail, seams):
    rows = {key: [] for key in ("prior", "seams", "misses")}
    for path in sorted((root / "test").glob("*/*.png")):
        image = read(path)
        base = layout.predict(image) | dict(detail.options(image)).get("network", False)
        mask = base | seams.predict(image)
        g = path.parent.name
        truth = (
            load_mask(root, g, path, image.shape[:2])
            if g != "good"
            else np.zeros(image.shape[:2], bool)
        )
        for key, m in (("prior", base), ("seams", mask)):
            rows[key].append((g, truth.sum(), (m & truth).sum(), m.sum()))
        if g == "logical_anomalies" and not (base & truth).any():
            rows["misses"].append(rows["seams"][-1])
    return {key: recount(results) for key, results in rows.items() if results}


def run(roots, seed):
    if len(roots) != 5 or len({p.resolve() for p in roots}) != 5:
        raise ValueError("Provide five distinct roots")
    baseline = {
        r[1]: " ".join(r[4:])
        for r in [
            line.split()
            for line in Path(f"shared_territories_{seed}.txt").read_text().splitlines()
        ]
        if r[2] == "neural"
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
        layout = Territories.learn(at.train(sources, seed), images[j], valid)
        seams = Seams.learn(layout, images[j], valid)
        if seams is None:
            yield f"{seed} {root.name} unchanged 0 {baseline[root.name]}"
            continue
        detail = Detail.learn(
            [x for i, x in enumerate(samples) if i != j], images[j], valid, seed
        )
        results = evaluate(root, layout, detail, seams)
        if results["prior"] != baseline[root.name]:
            raise ValueError("Prior predictions changed")
        for key, report in results.items():
            yield f"{seed} {root.name} {key} {len(seams.pairs)} {report}"


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    mode, seed, *paths = sys.argv[1:]
    path = Path(f"shared_seams_{int(seed)}.txt")
    lines = []
    for line in run(list(map(Path, paths)), int(seed)):
        print(line, flush=True)
        lines.append(line)
    result = "\n".join(lines) + "\n"
    if mode == "write":
        path.write_text(result)
    elif mode != "verify" or result != path.read_text():
        raise ValueError("Expected verify with matching results or write")

"""Refit from photographs and check the recorded alarm and overlap counts."""

import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .block_inspect import Reference, Shared, outlines
from .dense_paste_check import images
from .five_product_audit import COUNTS, audit
from .grid_context import describe


def grids(root, split):
    return np.stack([describe(im) for _, im in images(root, split)])


def run(roots):
    if [r.name for r in roots] != sorted(COUNTS):
        raise ValueError("Expected all five datasets")
    train = [grids(root, "train/good") for root in roots]
    models = {s: Shared.learn(train, int(s)) for s in ("42", "7")}
    results = {s: {} for s in models}
    for root, bank in zip(roots, train, strict=True):
        ref = Reference.learn(bank, grids(root, "validation/good"))
        samples = [
            (p, describe(im), im.shape[:2])
            for folder in sorted((root / "test").iterdir())
            if folder.is_dir()
            for p, im in images(folder, "")
        ]
        x, energy, n = ref.inputs(np.stack([z for _, z, _ in samples]))
        predictions = {
            s: outlines(model, x, energy, n, [shape for _, _, shape in samples])
            for s, model in models.items()
        }
        for s in models:
            results[s][root.name] = {}
        for (p, _, shape), a, b in zip(
            samples, predictions["42"], predictions["7"], strict=True
        ):
            group = p.parent.name
            truth = (
                load_mask(root, group, p, shape)
                if group != "good"
                else np.zeros(shape, bool)
            )
            for s, mask in [("42", a), ("7", b)]:
                results[s][root.name][group + "/" + p.stem] = [
                    int(truth.sum()),
                    int((mask & truth).sum()),
                    int(mask.sum()),
                ]
        print(root.name, "scored", flush=True)
    return results


def verify(results):
    from .block_extent_results import replay
    from .extent_mass_results import read

    data = read("block_blend")
    old = read("block_joint")
    for s, live in results.items():
        prior = {
            k: {**d, "scores": {"all" + s: data[k]["scores"]["mild" + s]}}
            for k, d in old.items()
        }
        expected = replay({k: d["images"] for k, d in data.items()}, prior, "region", s)
        differences = [
            (name, key, v, expected[name][key])
            for name, d in live.items()
            for key, v in d.items()
            if v != expected[name][key]
        ]
        if live != expected:
            raise ValueError(
                f"{s} changed {len(differences)} results {differences[:3]}"
            )
        print(s, [v for name, g, v in audit(live) if name == "all"])


if __name__ == "__main__":
    torch.set_num_threads(1)
    cv.setNumThreads(1)
    verify(run(sorted(map(Path, sys.argv[1:]), key=lambda r: r.name)))

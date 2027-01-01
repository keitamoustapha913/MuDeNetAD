"""Check archived upstream masks and measure both review stages directly."""

import json
import lzma
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from curved_consensus_audit import records
from localization_metrics import histograms, load_mask, summarize
from normal_parts.data import read
from normal_parts.warning_cache import score, unpack
from surface_joint import SurfaceJoint


def evaluate(model, root, archive, expected):
    counts = {}
    additions = {}
    stats = {key: [] for key in ("good", "logical_anomalies", "structural_anomalies")}
    with lzma.open(archive, "rb") as f:
        product, seed, keys = json.loads(f.readline())
        if product != root.name or seed != 42 or sorted(keys) != sorted(expected):
            raise ValueError("Wrong archive")
        for key in keys:
            path = root / "test" / (key + ".png")
            image = read(path)
            shape = image.shape[:2]
            prior = unpack(f.read((shape[0] * shape[1] + 7) // 8), shape)
            base, mask = model.stages(image, prior.copy())
            if prior.any() != base.any() or (
                base.any() and not np.array_equal(mask, base)
            ):
                raise ValueError("Unexpected change in routing")
            group = path.parent.name
            truth = (
                load_mask(root, group, path, shape)
                if group != "good"
                else np.zeros(shape, bool)
            )
            if score(prior, truth) != expected[key]:
                raise ValueError("Unexpected input mask")
            measured = score(base, truth)
            if measured != expected[key]:
                counts[key] = measured
            if not np.array_equal(mask, base):
                additions[key] = score(mask, truth)
            stats[group].append(histograms(mask.astype("B") * 255, truth))
        if f.read(1):
            raise ValueError("Trailing bytes")
    qualified = sorted(model.surface.groups) if model.surface is not None else []
    return [product, seed, len(keys), qualified, counts, additions, summarize(stats)]


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    i = int(sys.argv[1])
    roots = list(map(Path, sys.argv[2:]))
    if len(roots) != 5 or len(set(roots)) != 5:
        raise ValueError("Five roots required")
    root = roots[i]
    model = SurfaceJoint.fit(roots, root)
    result = evaluate(
        model,
        root,
        Path(f".artifacts/five/completion-42-{i}.xz"),
        records(42)[root.name],
    )
    print(json.dumps(result, allow_nan=False))

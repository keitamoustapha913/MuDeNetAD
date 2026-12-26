"""Refit normal landmark detectors or evaluate conditional component appearance."""

import json
import lzma
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from .area_landmarks import learn_landmarks
from .data import load_normals, read


def locate(root, seed):
    train = load_normals(root / "train/good")
    val = load_normals(root / "validation/good")
    detector = learn_landmarks(train, seed, refine=True)

    def row(im):
        return detector.locate(im)[0].tolist()

    return {
        "radius": float(detector.radius),
        "train": [row(im) for im in train],
        "val": [row(im) for im in val],
        "test": {
            f"{p.parent.name}/{p.stem}": row(read(p))
            for p in sorted((root / "test").glob("*/*.png"))
        },
    }


def evaluate(root, seed, points, *, rest=False):
    from localization_metrics import load_mask

    from .context_neighbors import ContextNeighbors
    from .paired_code import PairedCode
    from .patch_balance_results import read as load

    rows = load(points)
    for k in ("train", "val"):
        rows[k] = np.asarray(rows[k])
    train = load_normals(root / "train/good")
    val = load_normals(root / "validation/good")
    code = PairedCode.learn(train, val, rows, seed)
    model = ContextNeighbors.fit(code, train, val, rows)
    if not model.limits:
        raise ValueError("No reliable links")
    images = {}
    for path in sorted((root / "test").glob("*/*.png")):
        group = path.parent.name
        key = f"{group}/{path.stem}"
        im = read(path)
        proposals = model.masks(im, np.asarray(rows["test"][key]), rest=rest)
        truth = (
            load_mask(root, group, path, im.shape[:2])
            if group != "good"
            else np.zeros(im.shape[:2], bool)
        )
        images[key] = [
            int(truth.sum()),
            {
                k: [int((m & truth).sum()), int(m.sum())]
                for k, m in proposals.items()
                if m.any()
            },
        ]
    return {
        "limits": model.limits
        if rest
        else {k: v for k, v in model.limits.items() if k.isdigit()},
        "images": images,
    }


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    root = Path(sys.argv[1])
    seed = int(sys.argv[2])
    if "--points" in sys.argv:
        data = locate(root, seed)
    else:
        data = evaluate(
            root,
            seed,
            Path(sys.argv[4]) / f"{root.name}-{seed}.json.xz",
            rest="--rest" in sys.argv,
        )
    payload = json.dumps(data, allow_nan=False, separators=(",", ":")).encode()
    (Path(sys.argv[3]) / f"{root.name}-{seed}.json.xz").write_bytes(
        lzma.compress(payload)
    )

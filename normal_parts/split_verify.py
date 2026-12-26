"""Refit the bounded inspector and compare complete outputs with cached component masks."""

import json
import lzma
import sys
from contextlib import ExitStack
from pathlib import Path

import cv2 as cv
import torch

from localization_metrics import load_mask

from .data import load_normals, read
from .split_inspector import SplitInspector, capacity, expand
from .warning_cache import pack, paths, score, unpack


def verify(root, folder, seed, starts):
    model = SplitInspector.learn(
        load_normals(root / "train/good"),
        load_normals(root / "validation/good"),
        seed,
        surface_seeds=starts,
    )
    radii = [m.radius for m in model.models]
    limit = min(map(capacity, radii))
    rows = {}
    with ExitStack() as stack:
        streams = [
            stack.enter_context(lzma.open(folder / f"{tag}_{s}.bin.xz", "rb"))
            for tag, s in [("base", seed), *(("split", s) for s in starts)]
        ]
        for path in paths(root):
            im = read(path)
            mask = model.predict(im)
            raw = pack(mask)
            prior, *masks = [
                unpack(stream.read(len(raw)), mask.shape) for stream in streams
            ]
            candidate = expand(prior, masks)
            expected = prior if candidate.sum() > limit else candidate
            if raw != pack(expected):
                raise ValueError(f"Different integrated prediction on {path}")
            truth = (
                load_mask(root, path.parent.name, path, mask.shape)
                if path.parent.name != "good"
                else mask & False
            )
            rows[path.parent.name + "/" + path.stem] = score(mask, truth)
        if any(f.read(1) for f in streams):
            raise ValueError("Trailing masks")
    return {"radii": radii, "starts": starts, "images": rows, "route": model.route}


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    seed = int(sys.argv[3])
    data = verify(
        Path(sys.argv[1]), Path(sys.argv[2]), seed, list(map(int, sys.argv[4:]))
    )
    with lzma.open(f"normal_parts_split_live_{seed}.json.xz", "xt") as f:
        json.dump(data, f, allow_nan=False)

"""Refit the existing inspector and proposed surface model as independent controls."""

import lzma
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .data import load_normals, read
from .paired_detail import DetailInspector
from .substance_results import read as archive
from .surface_split import SurfaceSplit
from .warning_cache import pack, paths, score


def run(root, folder, seed, baseline):
    train = load_normals(root / "train/good")
    val = load_normals(root / "validation/good")
    if baseline:
        model = DetailInspector.learn(train, val, seed)
        ref = archive(Path("normal_parts_density_live.json.xz"))[str(seed)]["images"]
    else:
        model = SurfaceSplit.learn(train, val, seed)
        path = Path(f"normal_parts_surface_split_{seed}.json.xz")
        ref = archive(path)["images"] if path.exists() else None
    data = []
    for path in paths(root):
        im = read(path)
        key = path.parent.name + "/" + path.stem
        if baseline:
            mask = model.predict(im)
        else:
            mask = model.masks(im).get("max")
            if mask is None:
                mask = np.zeros(im.shape[:2], bool)
        if ref is not None:
            truth = (
                load_mask(root, path.parent.name, path, mask.shape)
                if path.parent.name != "good"
                else mask & False
            )
            row = ref[key]
            expected = row if baseline else [row[0], *row[1].get("max", [0, 0])]
            if score(mask, truth) != expected:
                raise ValueError(f"Different prediction on {key}")
        data.append(pack(mask))
    out = folder / f"{'base' if baseline else 'split'}_{seed}.bin.xz"
    compressed = lzma.compress(b"".join(data))
    if len(compressed) > 250000:
        raise ValueError("Unexpected mask archive size")
    with out.open("xb") as f:
        f.write(compressed)
    print(out, len(data), len(compressed), flush=True)


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    run(Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3]), sys.argv[4] == "base")

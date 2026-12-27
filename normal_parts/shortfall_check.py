"""Refit normal mobile segmentation and check low occupancy against weak landmarks."""

import json
import lzma
import sys
from pathlib import Path

import cv2 as cv
import torch

from localization_metrics import load_mask

from .data import load_normals, read
from .mobile_agreement import measure
from .mobile_residue import MobileResidue
from .motif_space import MotifSpace
from .patch_search import PatchSearch


def evaluate(model, space, val, root, extent):
    cal = [measure(model, im)[0]["total"] for im in val]
    images = {}
    for path in sorted(root.glob("test/*/*.png")):
        g = path.parent.name
        k = g + "/" + path.stem
        if extent[k][1][0] >= 0:
            continue
        im = read(path)
        total = measure(model, im)[0]["total"]
        free = space.extract(im)[0]
        truth = (
            load_mask(root, g, path, im.shape[:2]) if g != "good" else im[:, :, 0] < 0
        )
        images[k] = [
            int(truth.sum()),
            total,
            int((free & truth).sum()),
            int(free.sum()),
        ]
    return {"cal": cal, "images": images}


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    root, folder, seed = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3])
    train, val = [load_normals(root / g / "good") for g in ("train", "validation")]
    model = MobileResidue.learn(train, val, seed)
    if model is None:
        raise ValueError("Missing mobile inventory")
    space = MotifSpace(PatchSearch.learn(train), train)
    with lzma.open("normal_parts_mobile_extent.xz") as f:
        extent = json.load(f)[str(seed)][root.name]["images"]
    data = evaluate(model, space, val, root, extent)
    folder.mkdir(exist_ok=True, parents=True)
    with lzma.open(folder / f"{root.name}{seed}.xz", "wt") as f:
        json.dump(data, f, allow_nan=False)

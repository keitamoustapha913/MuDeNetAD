"""Refit normal fragment regressors and measure alternative reconstructions."""

import json
import lzma
import sys
from pathlib import Path

import cv2 as cv
import torch

from localization_metrics import load_mask

from .data import load_normals, read
from .slot_boundary import FragmentModel


def evaluate(model, root):
    images = {}
    for path in sorted(root.glob("test/*/*.png")):
        im = read(path)
        opts = model.options(im)
        g = path.parent.name
        t = load_mask(root, g, path, im.shape[:2]) if g != "good" else im[:, :, 0] < 0
        images[g + "/" + path.stem] = [
            int(t.sum()),
            {k: [int((m & t).sum()), int(m.sum())] for k, m in opts.items()},
        ]
    return {
        "mean": model.mean.tolist(),
        "images": images,
    }


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    root, folder, seed = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3])
    train, val = [load_normals(root / g / "good") for g in ("train", "validation")]
    model = FragmentModel.learn(train, val, seed)
    data = evaluate(model, root) if model is not None else None
    with lzma.open(folder / f"{root.name}{seed}.xz", "wt") as f:
        json.dump(data, f, allow_nan=False)

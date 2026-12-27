"""Reproduce the synthetic stain bank and measure all calibrated colour proposals."""

import sys
from pathlib import Path

import cv2 as cv
import torch

from localization_metrics import load_mask

from .colour_support import Support, code
from .data import load_normals, read
from .extent_mass_results import read as archive
from .site_pigment import estimate, simulate, variants


def evaluate(root, model, banks):
    result = {s: {} for s in banks}
    for path in sorted(root.glob("test/*/*.png")):
        im = read(path)
        opts = model.options(im)
        for s, bank in banks.items():
            mask = opts[s]
            if mask.sum() <= model.limits[s]:
                continue
            field = model.tables[s][code(im)]
            scores = estimate(bank, field, mask)
            masks = variants(mask)
            truth = (
                load_mask(root, path.parent.name, path, im.shape[:2])
                if path.parent.name != "good"
                else mask & False
            )
            counts = [[int((m & truth).sum()), int(m.sum())] for m in masks]
            result[s][path.parent.name + "/" + path.stem] = [
                int(truth.sum()),
                scores.tolist(),
                counts,
            ]
    return result


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    root = Path(sys.argv[1])
    train, val = [load_normals(root / g / "good") for g in ("train", "validation")]
    model = Support(train, val)
    banks = {s: simulate(train, t, int(s)) for s, t in model.tables.items()}
    saved = archive("site_pigment")[root.name]
    if evaluate(root, model, banks) != saved:
        raise ValueError("Different colour estimates")
    print("Verified", sum(map(len, saved.values())), "estimates")

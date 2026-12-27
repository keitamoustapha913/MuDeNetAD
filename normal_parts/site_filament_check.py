"""Refit the same proposal network on every product and recount nonempty masks."""

import sys
from pathlib import Path

import cv2 as cv
import torch

from .data import load_normals, read
from .extent_mass_results import read as archive
from .site_bruise_check import recount
from .site_filament import learn


def evaluate(root):
    train, val = [load_normals(root / g / "good") for g in ("train", "validation")]
    seeds = (42, 7)
    inspect = learn(train, val, seeds)
    result = {str(s): {} for s in seeds}
    for path in sorted(root.glob("test/*/*.png")):
        for s, m in inspect(read(path)).items():
            if m.any():
                result[str(s)].update(recount([path], root, [m]))
    return result


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    for path in sys.argv[1:]:
        root = Path(path)
        if evaluate(root) != archive("site_filament")[root.name]:
            raise ValueError("Different line proposals")
        print(root.name, "verified both fits", flush=True)

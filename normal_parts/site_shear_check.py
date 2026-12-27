"""Learn displaced material from healthy photos and count proposed pixels."""

import sys
from pathlib import Path

import cv2 as cv
import torch

from .data import load_normals, read
from .extent_mass_results import read as archive
from .site_bruise_check import recount
from .site_shear import Shear


def collect(roots):
    data = {}
    for root in roots:
        train, val = [load_normals(root / g / "good") for g in ("train", "validation")]
        detector = Shear.learn(train, val)
        data[root.name] = None
        print(root.name, detector is not None, flush=True)
        if detector is not None:
            rows = {
                s: {
                    str(t): {}
                    for t in (
                        "base",
                        "single",
                        "pair",
                        "repeat",
                        "confirmed",
                        "independent",
                    )
                }
                for s in ("42", "7")
            }
            for p in sorted(root.glob("test/*/*.png")):
                for seed, tag, mask in detector.options(read(p)):
                    rows[seed][tag].update(recount([p], root, [mask]))
            data[root.name] = rows
    return data


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    if collect(map(Path, sys.argv[1:])) != archive("site_shear_confirmed"):
        raise ValueError("Different rim predictions")

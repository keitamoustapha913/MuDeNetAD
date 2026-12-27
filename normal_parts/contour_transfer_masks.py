"""Refit normal patch networks and verify their unrefined regions before comparing outlines."""

import lzma
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from .cohort import nearby, options, outline
from .cohort_results import ARCHIVE
from .cohort_results import read as load
from .cohort_second import next_group
from .data import read
from .habitat import descriptor, fit
from .rupture_check import PAIRS


def path_for(folder, root, seed, k):
    return folder / root.name / seed / (k + ".xz")


def regenerate(root, folder):
    train = [read(p) for p in sorted(root.glob("train/good/*.png"))[::4]]
    bank, sub = next_group(train)
    around = nearby(sub)
    for seed, seeds in PAIRS.items():
        nets = fit(bank, seeds, 16)
        record = load(ARCHIVE)[seed]["second"][root.name]
        verified = 0
        for k, (_, v, counts) in record["images"].items():
            if counts is None:
                continue
            image = read(root / "test" / (k + ".png"))
            opts = options(nets, sub, around, descriptor(image)[around])
            np.testing.assert_allclose([s for s, _ in opts], v, rtol=1e-4, atol=1e-4)
            mask = outline(image, opts[2][1])
            if mask.sum() != counts[1]:
                raise ValueError("Different proposal area")
            path = path_for(folder, root, seed, k)
            path.parent.mkdir(parents=True, exist_ok=True)
            with lzma.open(path, "wb", preset=1) as f:
                f.write(np.packbits(mask).tobytes())
            verified += 1
        print(root.name, seed, verified, flush=True)


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    for root in map(Path, sys.argv[2:]):
        regenerate(root, Path(sys.argv[1]))

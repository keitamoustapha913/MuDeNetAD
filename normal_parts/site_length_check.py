"""Refit normal paired measurements and verify four-view agreement."""

import sys
from pathlib import Path

import cv2 as cv
import torch

from .data import load_normals, read
from .extent_mass_results import read as archive
from .mobile_extent import MobileExtent
from .site_length import count


def check(root):
    train, val = [load_normals(root / g / "good") for g in ("train", "validation")]
    peak = archive("peak_set_full")[root.name][1]
    for s, record in archive("site_length").items():
        model = MobileExtent.learn(train, val, int(s))
        dense = archive("extent_dense")[root.name][s]
        votes = {}
        for k, v in dense["methods"]["length"].items():
            if not v[2] or peak[k][1]["presence" + s][2]:
                continue
            image = read(root / "test" / (k + ".png"))
            votes[k] = count(model, image, *model.measure(image))
        if votes != record[root.name]:
            raise ValueError("Different paired length votes")
        print(s, len(votes), "verified", flush=True)


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    check(Path(sys.argv[1]))

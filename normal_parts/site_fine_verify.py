"""Refit without queries and verify live supplemental masks against archived counts."""

import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .block_extent import fit, pairs
from .dense_paste_check import images
from .extent_mass_results import read
from .role_vacancy_check import GROUPS
from .site_fine import fine, inspect
from .site_match_results import decisions


def verify(roots):
    archive = read("site_fine")
    coarse = read("site_scale")
    if [r.name for r in roots] != sorted(archive):
        raise ValueError("Supply all five products")
    banks = []
    examples = []
    for root in roots:
        train = [im for _, im in images(root, "train/good")]
        banks.append(train)
        grids = np.stack([fine(im) for im in train])
        examples.append(pairs(grids, grids[:0])[0])
        print(root.name, "prepared", flush=True)
    nets = {s: fit(examples, int(s)) for s in ("42", "7")}
    for root, train in zip(roots, banks, strict=True):
        val = [im for _, im in images(root, "validation/good")]
        paths, photos = zip(
            *(pair for g in GROUPS for pair in images(root, "test/" + g)), strict=True
        )
        record = archive[root.name]
        confirmation = decisions(coarse[root.name], "postlocal", 1)
        if set(confirmation) != {p.parent.name + "/" + p.stem for p in paths}:
            raise ValueError("Different photos")
        for seed, net in nets.items():
            tag = "region" + seed
            flags = decisions(record, tag, 0)
            blank = (np.zeros(im.shape[:2], bool) for im in photos)
            masks = inspect(blank, net, train, val, photos)
            marked = 0
            for path, mask in zip(paths, masks, strict=True):
                key = path.parent.name + "/" + path.stem
                expected = (
                    record["images"][key][tag]
                    if flags[key] and confirmation[key]
                    else [0, 0]
                )
                hit = 0
                if mask.any():
                    marked += 1
                    if path.parent.name != "good":
                        hit = int(
                            (
                                mask
                                & load_mask(root, path.parent.name, path, mask.shape)
                            ).sum()
                        )
                if expected != [hit, int(mask.sum())]:
                    raise ValueError(f"Different live output {root.name} {key} {seed}")
            print(
                root.name, seed, len(paths), "verified", marked, "proposals", flush=True
            )


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    verify(sorted(map(Path, sys.argv[1:]), key=lambda r: r.name))

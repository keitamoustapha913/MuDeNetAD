"""Recount only proposals stronger than the maximum normal response."""

import json
import lzma
import sys
from pathlib import Path

import cv2 as cv
import torch

from localization_metrics import load_mask

from .data import read
from .five_product_audit import COUNTS
from .site_residue import fields, fit, outline, reduce, score, training_set


def run(roots):
    banks = {}
    sets = []
    for root in roots:
        bank, ds = training_set(read(p) for p in sorted(root.glob("train/good/*.png")))
        sets.append(ds)
        banks[root.name] = bank
        print(root.name, "prepared", flush=True)
    nets = {
        prefix + str(seed): fit(sets, seed, bool(prefix))
        for prefix in ("", "raw")
        for seed in (42, 7)
    }
    result = {}
    for root in roots:
        bank = banks.pop(root.name)
        limits = dict.fromkeys(nets, 0.0)
        for p in sorted(root.glob("validation/good/*.png")):
            for key, field in fields(bank, reduce(read(p)), nets).items():
                limits[key] = max(limits[key], score(field))
        rows = {}
        for p in sorted(root.glob("test/*/*.png")):
            im = read(p)
            truth = None
            row = {}
            for key, field in fields(bank, reduce(im), nets).items():
                peak = score(field)
                if peak <= limits[key]:
                    continue
                if truth is None and p.parent.name != "good":
                    truth = load_mask(root, p.parent.name, p, im.shape[:2])
                row[key] = [round(peak / max(limits[key], 1e-8), 5)]
                for ratio in (0.15, 0.3, 0.5):
                    mask = outline(field, im.shape[:2], ratio)
                    row[key].append(
                        [
                            0 if truth is None else int((mask & truth).sum()),
                            int(mask.sum()),
                        ]
                    )
            rows[p.parent.name + "/" + p.stem] = row
        result[root.name] = rows
        print(root.name, limits, flush=True)
    return result


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    roots = sorted(map(Path, sys.argv[1:]), key=lambda r: r.name)
    if [r.name for r in roots] != sorted(COUNTS):
        raise ValueError("Supply all five collections")
    data = run(roots)
    with lzma.open("normal_parts_site_residue.xz", "wt") as f:
        json.dump(data, f, allow_nan=False)

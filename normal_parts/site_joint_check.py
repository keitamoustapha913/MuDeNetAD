import json
import lzma
import sys
from pathlib import Path

import cv2 as cv
import torch

from localization_metrics import load_mask

from .bridge import discover
from .data import load_normals, read
from .five_product_audit import COUNTS
from .site_joint import fit, proposals, sample


def run(root):
    train = load_normals(root / "train/good")
    found = discover(train)
    if found is None:
        return None
    samples = sample(train, found)
    if samples is None:
        return None
    data = {}
    for s in (42, 7):
        model = fit(samples, s)
        if model is None:
            return None
        print(model[-1], flush=True)
        if any(
            proposals(read(p), found, model) is not None
            for p in sorted(root.glob("validation/good/*.png"))
        ):
            return None
        rows = {}
        for p in sorted(root.glob("test/*/*.png")):
            im = read(p)
            rec = proposals(im, found, model)
            key = p.parent.name + "/" + p.stem
            rows[key] = None
            if rec is not None:
                kind, masks = rec
                truth = (
                    load_mask(root, p.parent.name, p, im.shape[:2])
                    if p.parent.name != "good"
                    else None
                )
                opts = [
                    [int((m & truth).sum()) if truth is not None else 0, int(m.sum())]
                    for m in masks
                ]
                rows[key] = [kind, *opts]
                if s == 42:
                    print(key, kind, opts[0], opts[4:], flush=True)
        data[str(s)] = rows
    return data


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    roots = list(map(Path, sys.argv[1:]))
    if sorted(r.name for r in roots) != sorted(COUNTS):
        raise ValueError("Supply all five products")
    data = {r.name: run(r) for r in roots}
    with lzma.open("normal_parts_site_joint.xz", "wt") as f:
        json.dump(data, f, allow_nan=False)

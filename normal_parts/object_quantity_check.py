"""Use identical normal vocabulary weights on all automatically found motif sets."""

import json
import lzma
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .conserved import inputs, learn
from .data import load_normals, read
from .object_quantity import ObjectQuantity
from .patch_search import PatchSearch

if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    from .object_partition import ObjectPartition

    partition = sys.argv[2] == "--partition"
    roots = list(map(Path, sys.argv[3:] if partition else sys.argv[2:]))
    banks = []
    for root in roots:
        train = load_normals(root / "train/good")
        search = PatchSearch.learn(train)
        print(
            root.name,
            None if search is None else (search.count, search.outer),
            flush=True,
        )
        banks.append(
            (
                torch.stack([inputs(im, 64) for im in train]),
                train if search is not None else None,
                search,
            )
        )
        del train
    records = {}
    for seed in (42, 7):
        model = learn([b[0] for b in banks], seed)
        records[str(seed)] = {}
        for root, (_, train, search) in zip(roots, banks, strict=True):
            if search is None:
                records[str(seed)][root.name] = None
                continue
            val = load_normals(root / "validation/good")
            m = (
                ObjectPartition(search, model, train, val, seed)
                if partition
                else ObjectQuantity(search, model, train, val)
            )
            print(seed, root.name, m.report, flush=True)
            rows = {}
            for path in sorted((root / "test").glob("*/*.png")):
                im = read(path)
                opts = m.masks(im)
                group = path.parent.name
                truth = (
                    load_mask(root, group, path, im.shape[:2])
                    if group != "good"
                    else np.zeros(im.shape[:2], bool)
                )
                rows[group + "/" + path.stem] = [
                    int(truth.sum()),
                    {
                        k: [int((v & truth).sum()), int(v.sum())]
                        for k, v in opts.items()
                    },
                ]
            records[str(seed)][root.name] = {"images": rows, "report": m.report}
    with lzma.open(sys.argv[1], "wt") as f:
        json.dump(records, f, allow_nan=False)

"""Fit once per seed across all collections. Measure standalone missing-detail masks."""

import json
import lzma
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .data import read
from .fixed_detail import FixedDetail, learn, planes, reference, samples


def evaluate(root, ref, net, detector=FixedDetail):
    check = detector(
        ref, net, (read(p) for p in sorted((root / "validation/good").glob("*.png")))
    )
    rows = {}
    for path in sorted((root / "test").glob("*/*.png")):
        im = read(path)
        opts = check.predict(im)
        group = path.parent.name
        truth = (
            load_mask(root, group, path, im.shape[:2])
            if group != "good"
            else np.zeros(im.shape[:2], bool)
        )
        rows[group + "/" + path.stem] = [
            int(truth.sum()),
            {k: [int((m & truth).sum()), int(m.sum())] for k, m in opts.items()},
        ]
    return {"images": rows, "limits": check.limits}


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    from functools import partial

    from .detail_displacement import Displacement, nearby

    shifted = sys.argv[2] == "--nearby"
    roots = list(map(Path, sys.argv[3:] if shifted else sys.argv[2:]))
    refs = []
    groups = []
    for root in roots:
        train = np.stack(
            [planes(read(p)) for p in sorted((root / "train/good").glob("*.png"))]
        )
        ref = reference(train)
        groups.append(samples(train, ref, 42))
        refs.append(
            (
                ref,
                partial(Displacement, low=nearby(train, ref))
                if shifted
                else FixedDetail,
            )
        )
        del train
        print(root.name, flush=True)
    records = {}
    for seed in (42, 7):
        model = learn(groups, seed)
        records[str(seed)] = {}
        for root, (ref, detector) in zip(roots, refs, strict=True):
            r = evaluate(root, ref, model, detector)
            records[str(seed)][root.name] = r
            print(seed, root.name, r["limits"], flush=True)
    with lzma.open(sys.argv[1], "wt") as f:
        json.dump(records, f, allow_nan=False)

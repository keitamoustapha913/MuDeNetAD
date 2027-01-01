import json
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from context_consensus import Consensus
from context_density import project
from context_density_check import views
from context_weave_transfer_report import source
from localization_metrics import load_mask
from normal_parts.data import read
from normal_parts.warning_cache import score


def check(root, fresh=False):
    ref = source()[root.name]
    train, valid = [
        views(sorted((root / f / "good").glob("*.png")))
        for f in ("train", "validation")
    ]
    out = []
    groups = (
        ((101, 103, 107, 109), (113, 127, 131, 137))
        if fresh
        else ((42, 7, 13, 29), (31, 17, 5, 11))
    )
    for seeds in groups:
        model = Consensus(train, valid, seeds)
        rows = {}
        for k, d in ref.items():
            if d[2]:
                continue
            p = root / "test" / (k + ".png")
            im = read(p)
            masks, proposals = model.inspect(im)
            if proposals or d[0]:
                t = (
                    np.zeros(im.shape[:2], bool)
                    if p.parent.name == "good"
                    else load_mask(root, p.parent.name, p, im.shape[:2])
                )
                hits = []
                if t.any():
                    cover = np.stack([project(m, t.shape)[t] for m in masks])
                    hits = cover.sum(1).tolist() + [int(cover.sum(0).max())]
                rows[k] = [
                    hits,
                    [
                        [
                            votes,
                            round(distance, 6),
                            [round(x, 6) for x in z],
                            score(area, t),
                        ]
                        for votes, distance, z, area in proposals
                    ],
                ]
        out.append(rows)
    return root.name, out


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    print(
        json.dumps(
            check(Path(sys.argv[1]), sys.argv[2:] == ["fresh"]),
            separators=(",", ":"),
            allow_nan=False,
        )
    )

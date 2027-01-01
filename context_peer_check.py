import json
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from context_density import observe
from context_density_check import views
from context_peer import Peer
from context_weave_transfer_report import source
from localization_metrics import load_mask
from normal_parts.data import read
from normal_parts.warning_cache import score


def check(root):
    ref = source()[root.name]
    data = [
        views(sorted((root / f / "good").glob("*.png")))
        for f in ("train", "validation")
    ]
    model = Peer.learn(*data)
    rows = {}
    for k, d in ref.items():
        if d[2]:
            continue
        p = root / "test" / (k + ".png")
        im = read(p)
        proposals = list(model.proposals(observe(im), im.shape[:2]))
        if proposals:
            t = (
                np.zeros(im.shape[:2], bool)
                if p.parent.name == "good"
                else load_mask(root, p.parent.name, p, im.shape[:2])
            )
            rows[k] = [[a.tolist(), score(b, t), score(c, t)] for a, b, c in proposals]
    return root.name, model.limits.tolist(), rows


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    print(json.dumps(check(Path(sys.argv[1])), separators=(",", ":"), allow_nan=False))

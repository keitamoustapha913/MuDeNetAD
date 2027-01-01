import json
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from context_annulus import compare, fit
from context_density import observe
from context_density_check import views
from context_peer import Peer
from localization_metrics import load_mask
from normal_parts.data import read
from normal_parts.warning_cache import score


def check(root, index):
    name, limits, rows = json.loads(Path(f"context_peer_{index}.txt").read_text())
    if root.name != name:
        raise ValueError("Wrong category")
    if not rows:
        return name, {}
    train, valid = [
        views(sorted((root / f / "good").glob("*.png")))
        for f in ("train", "validation")
    ]
    peer = Peer.learn(train, valid)
    if not np.allclose(limits, peer.limits):
        raise ValueError("Calibration changed")
    bank = train[..., :5].contiguous()
    held = valid[..., :5].contiguous()
    models = [fit(bank, s, r) for r in (3, 7) for s in (42, 7)]
    out = {}
    for k, old in rows.items():
        path = root / "test" / (k + ".png")
        im = read(path)
        v = observe(im)
        masks = list(peer.proposals(v, im.shape[:2]))
        t = (
            np.zeros(im.shape[:2], bool)
            if path.parent.name == "good"
            else load_mask(root, path.parent.name, path, im.shape[:2])
        )
        out[k] = []
        for (_, area, core), (_, a, c) in zip(masks, old, strict=True):
            if score(area, t) != a or score(core, t) != c:
                raise ValueError("Different component")
            grid = (
                cv.resize(
                    area.astype("B"), v.shape[1::-1], interpolation=cv.INTER_NEAREST
                )
                > 0
            )
            z = compare(models, held, v[..., :5], grid)
            out[k].append(z.round(5).tolist())
    return name, out


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    print(
        json.dumps(
            check(Path(sys.argv[2]), int(sys.argv[1])),
            separators=(",", ":"),
            allow_nan=False,
        )
    )

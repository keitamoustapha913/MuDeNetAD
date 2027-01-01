"""Recalibrate regional warnings with healthy evidence at their own locations."""

import cv2 as cv
import numpy as np

from context_density import maps, project
from context_region import regions


def strength(field, rule):
    labels, mass = regions(field, rule.level)
    return (mass[labels] / max(rule.limit, 1e-8)).astype("f")


def calibrate(models, train):
    ceilings = []
    for net, rule in models:
        high = np.ones(train.shape[1:3], "f")
        for field in maps(net, train):
            np.maximum(high, strength(field, rule), out=high)
        ceilings.append(high)
    return np.stack(ceilings)


def ratios(models, ceilings, view):
    evidence = np.stack([strength(next(maps(m, view[None])), r) for m, r in models])
    global_max = ceilings.max((1, 2), keepdims=True)
    nearby = np.stack([cv.dilate(f, np.ones((5, 5), "uint8")) for f in ceilings])
    return np.stack([(evidence / b).min(0) for b in (1, global_max, ceilings, nearby)])


def evaluate(root, index):
    import json
    from pathlib import Path

    from context_density import observe
    from context_density_check import views
    from context_peer import Peer
    from localization_metrics import load_mask
    from normal_parts.data import read
    from normal_parts.warning_cache import score

    p, limits, rows = json.loads(Path(f"context_peer_{index}.txt").read_text())
    if p != root.name:
        raise ValueError("Wrong category")
    if not rows:
        return p, {}
    train, valid = [
        views(sorted((root / f / "good").glob("*.png")))
        for f in ("train", "validation")
    ]
    m = Peer.learn(train, valid)
    if not np.allclose(limits, m.limits):
        raise ValueError("Calibration changed")
    ceilings = calibrate(m.models, train)
    results = {}
    for k, expected in rows.items():
        path = root / "test" / (k + ".png")
        im = read(path)
        v = observe(im)
        t = (
            np.zeros(im.shape[:2], bool)
            if path.parent.name == "good"
            else load_mask(root, path.parent.name, path, im.shape[:2])
        )
        r = ratios(m.models, ceilings, v)
        core = project(r[0] > 1, t.shape)
        if score(core, t) != [
            int(t.sum()),
            sum(a[2][1] for a in expected),
            sum(a[2][2] for a in expected),
        ]:
            raise ValueError("Changed spatial support")
        results[k] = r.max((1, 2)).tolist()
    return p, results


if __name__ == "__main__":
    import json
    import sys
    from pathlib import Path

    import torch

    cv.setNumThreads(1)
    torch.set_num_threads(1)
    print(
        json.dumps(
            evaluate(Path(sys.argv[2]), int(sys.argv[1])),
            separators=(",", ":"),
            allow_nan=False,
        )
    )

from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .data import read
from .site_ripple import describe, fit


def run(root):
    train = np.stack(
        [describe(read(p))[::2, ::2] for p in sorted(root.glob("train/good/*.png"))]
    )
    nets = [fit(train, s) for s in (42, 7)]
    from .site_ripple import grouped, pooled_calibration

    cal = pooled_calibration(
        nets, (read(p) for p in sorted(root.glob("validation/good/*.png")))
    )
    print(cal[0], cal[2], flush=True)
    data = {}
    for p in sorted(root.glob("test/*/*.png")):
        im = read(p)
        base, scores, f, component = grouped(nets, cal, im)
        key = p.parent.name + "/" + p.stem
        data[key] = [base.tolist(), scores.tolist()]
        if max(scores.max(), base.max()) > 0.5:
            t = (
                load_mask(root, p.parent.name, p, im.shape[:2])
                if p.parent.name != "good"
                else np.zeros(im.shape[:2], bool)
            )
            z = cv.resize(f, im.shape[1::-1])
            for c in (0.2, 0.3, 0.4, 0.5, 0.6):
                m = z > c * f.max()
                data[key].append([int((t & m).sum()), int(m.sum())])
            for c in (0.25, 0.35, 0.5):
                m = cv.resize(component, im.shape[1::-1]) > c * f.max()
                data[key].append([int((t & m).sum()), int(m.sum())])
    return data


if __name__ == "__main__":
    import json
    import lzma

    torch.set_num_threads(1)
    cv.setNumThreads(1)
    import sys

    from .extent_mass_results import read as archive
    from .site_route import candidate

    routes = archive("site_set")
    roots = list(map(Path, sys.argv[1:]))
    if sorted(r.name for r in roots) != sorted(routes):
        raise ValueError("Supply all five collections")
    data = {}
    for root in roots:
        info = routes[root.name][0]
        mode = candidate(
            info["separation"], info.get("validation", 0), info.get("stable", 0)
        )
        data[root.name] = run(root) if mode == "mobile" else None
    with lzma.open("normal_parts_site_ripple.xz", "wt") as f:
        json.dump(data, f, allow_nan=False)

"""Check whether intact sets teach more than regrouped sets at matched seeds."""

import json
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from normal_parts.data import read
from paired_live import checked
from set_dependence import appearance, assess, fit, radius, shuffled


def evaluate(data, seed):
    held = np.arange(len(data)) % 5 == 0
    x, q = data[~held], data[held]
    real = fit(x, seed)
    control = fit(shuffled(x, 815), seed)
    return {
        "training": assess(real(x)),
        "held": assess(real(q)),
        "control": assess(control(q)),
        "mixed": assess(real(shuffled(q, 917))),
    }


def check(directory):
    import io

    from learned_composition import signature

    tag = (directory / "identity").read_bytes()
    state = json.loads(tag.split(b"\n", 1)[0])[0]
    roots = [Path(p["path"]) for p in state["products"]]
    if signature(roots, state["seed"])[0] != tag.split(b"\n", 1)[0]:
        raise ValueError("Source inputs changed")
    for i, root in enumerate(roots):
        raw = checked(directory / f"landmarks-{i}.npy", tag)
        pts = np.load(io.BytesIO(raw), allow_pickle=False)[:, :-1, :2]
        r = radius(pts[np.arange(len(pts)) % 5 != 0])
        paths = sorted((root / "train/good").glob("*.png"))
        data = np.stack(
            [appearance(read(p), xy, r) for p, xy in zip(paths, pts, strict=True)]
        )
        print(
            json.dumps(
                [root.name, pts.shape[:2], r, {s: evaluate(data, s) for s in [42, 7]}],
                allow_nan=False,
            ),
            flush=True,
        )


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    check(Path(sys.argv[1]))

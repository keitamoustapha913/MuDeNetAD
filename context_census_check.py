import json
import sys
from pathlib import Path

import cv2 as cv
import torch

from context_census import Census, estimates
from normal_parts.data import load_normals, read


def check(root, seed, ends=False):
    obj = Census.learn(
        load_normals(root / "train/good"),
        load_normals(root / "validation/good"),
        seed,
        ends,
    )
    if obj is None:
        return None
    rows = {
        p.parent.name + "/" + p.stem: estimates(obj.model, read(p)).tolist()
        for p in sorted((root / "test").glob("*/*.png"))
    }
    return [obj.target.tolist(), obj.healthy.tolist(), rows]


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    print(
        json.dumps(
            check(Path(sys.argv[1]), int(sys.argv[2]), "--ends" in sys.argv),
            separators=(",", ":"),
            allow_nan=False,
        )
    )

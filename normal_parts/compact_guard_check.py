"""Verify the independent compact alarm before challenging a mobile shortage."""

import json
import sys
from pathlib import Path

import cv2 as cv
import torch

from .data import load_normals, read
from .set_balance import BalancedParts


def run(root, seed):
    model = BalancedParts.learn(
        load_normals(root / "train/good"), load_normals(root / "validation/good"), seed
    )
    data = json.loads(Path("normal_parts_hidden_anchor_results.json").read_text())[
        str(seed)
    ]["images"]
    return {
        k: int(model.predict(read(root / "test" / f"{k}.png")).sum())
        for k, (_, _, v) in data.items()
        if v
    }


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    print(
        json.dumps(
            run(Path(sys.argv[2]), int(sys.argv[1])),
            separators=(",", ":"),
            allow_nan=False,
        )
    )

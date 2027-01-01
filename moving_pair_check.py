import base64
import json
import sys
import zlib
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask
from moving_pair import PairReview, prepare_pairs
from normal_parts.data import load_normals, read
from normal_parts.warning_cache import score


def check(root):
    data = prepare_pairs(load_normals(root / "train/good"))
    if data is None:
        return None
    models = {
        name + str(seed): PairReview(data, seed, shuffle)
        for seed in (42, 7)
        for name, shuffle in [("pair", False), ("random", True)]
    }
    result = {}
    for split in ("validation", "test"):
        for path in sorted((root / split).glob("*/*.png")):
            image = read(path)
            group = path.parent.name
            truth = (
                load_mask(root, group, path, image.shape[:2])
                if group != "good"
                else np.zeros(image.shape[:2], bool)
            )
            row = {}
            for name, m in models.items():
                v, mask = m.measure(image)
                if v > 0 and mask.any():
                    row[name] = [v, score(mask, truth)]
            result[split + "/" + group + "/" + path.stem] = row
    return [
        {
            n: [m.separated, None if m.sizes is None else m.sizes.tolist()]
            for n, m in models.items()
        },
        result,
    ]


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    for folder in sys.argv[1:]:
        if len(sys.argv) > 2:
            data = prepare_pairs(load_normals(Path(folder) / "train/good"))
            print(Path(folder).name, None if data is None else len(data[2]))
            del data
        else:
            data = json.dumps(
                check(Path(folder)), allow_nan=False, separators=(",", ":")
            ).encode()
            print(base64.b64encode(zlib.compress(data, 9)).decode())

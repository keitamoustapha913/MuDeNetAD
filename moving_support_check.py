import base64
import json
import sys
import zlib
from pathlib import Path

import cv2 as cv
import torch

from moving_pair import prepare_pairs
from moving_support import SupportedPair, compact
from normal_parts.data import load_normals, read


def archive():
    return json.loads(
        zlib.decompress(base64.b64decode(Path("moving_pair_results.txt").read_bytes()))
    )[1]


def check(root):
    data = prepare_pairs(load_normals(root / "train/good"))
    rows = archive()
    out = {}
    for seed in (42, 7):
        model = SupportedPair(data, seed)
        scores = {}
        for k, r in rows.items():
            if "pair" + str(seed) not in r:
                continue
            values = model.scores(read(root / (k + ".png")))
            if abs(values["raw"] - r["pair" + str(seed)][0]) > 1e-5:
                raise ValueError(k)
            scores[k] = values
        out[str(seed)] = scores
    return compact(out)


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    print(json.dumps(check(Path(sys.argv[1])), allow_nan=False, separators=(",", ":")))

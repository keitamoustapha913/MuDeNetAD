"""Evaluate smooth ridge transfer with a normal-image search envelope."""

import json
import lzma
import sys
from pathlib import Path

import cv2 as cv
import torch

from .data import load_normals
from .edge_progress import comparison
from .variable_lines import learn_many
from .warning_cache import score, verified_masks


def check(root, cache, whole):
    train = load_normals(root / "train/good")
    val = load_normals(root / "validation/good")
    models = learn_many(train, val, ("42", "7", "13", "31"), whole=whole)
    print([(s, net.box, net.limit) for s, net in models.items()], flush=True)
    records = {
        s: {"limit": net.limit, "box": net.box, "images": {}}
        for s, net in models.items()
    }
    for s, rows in comparison(Path("."))[0].items():
        for k, im, m, t in verified_masks(root, cache, s, {"images": rows}):
            for start, net in models.items():
                data = records[start]["images"]
                if s != "42" and k not in data:
                    continue
                value, mask = net.response(im)
                if value > net.limit:
                    record = data.setdefault(
                        k, {"value": value, "mask": score(mask, t)}
                    )
                    record[s] = score(mask & m, t)
                    if record[s][2]:
                        print(s, start, k, rows[k], record, flush=True)
    return records


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    data = check(Path(sys.argv[1]), Path(sys.argv[2]), "--whole" in sys.argv)
    with lzma.open(Path(sys.argv[3]), "xt") as f:
        json.dump(data, f, allow_nan=False)

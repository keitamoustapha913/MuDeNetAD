"""Audit whether the learned smooth line evidence spans the full defect."""

import json
import lzma
import sys
from pathlib import Path

import cv2 as cv
import torch

from .data import load_normals
from .edge_progress import comparison
from .substance_results import read
from .variable_lines import expand, gaps, learn_many
from .warning_cache import score, verified_masks


def check(root, cache):
    data = read(Path("normal_parts_lines_variable.json.xz"))
    train = load_normals(root / "train/good")
    val = load_normals(root / "validation/good")
    models = learn_many(train, val, tuple(data))
    results = {}
    for s, rows in comparison(Path("."))[0].items():
        results[s] = {}
        for k, im, m, t in verified_masks(root, cache, s, {"images": rows}):
            for start, net in models.items():
                record = data[start]["images"].get(k)
                if record is None:
                    continue
                mask = net.predict(im)
                if (
                    mask is None
                    or score(mask, t) != record["mask"]
                    or score(mask & m, t) != record[s]
                ):
                    raise ValueError("Non-reproducible ridge")
                if not (mask & m).any():
                    continue
                options = [gaps(m, mask)] + [
                    score(expand(im, m, mask, f), t)
                    for f in (0.0, 0.01, 0.03, 0.05, 0.1)
                ]
                if start == s:
                    print(s, k, rows[k], options, flush=True)
                results[s].setdefault(k, {})[start] = options
    return results


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    data = check(Path(sys.argv[1]), Path(sys.argv[2]))
    with lzma.open(Path(sys.argv[3]), "xt") as f:
        json.dump(data, f, allow_nan=False)

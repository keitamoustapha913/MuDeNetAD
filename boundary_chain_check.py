import json
import lzma
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from boundary_chain import Chain, fit_strips, votes
from boundary_strip_report import prior
from context_rescue_report import combined_tables
from localization_metrics import load_mask
from normal_parts.data import read
from normal_parts.warning_cache import score, unpack


def check(roots, i):
    root = roots[i]
    original = prior()[root.name]
    before = combined_tables()[root.name]
    chain = Chain(roots, root)
    strips = fit_strips(roots)
    rows = {}
    with lzma.open(f".artifacts/five/completion-42-{i}.xz", "rb") as f:
        name, seed, keys = json.loads(f.readline())
        if (
            name != root.name
            or seed != 42
            or sorted(keys) != sorted(original)
            or original.keys() != before.keys()
        ):
            raise ValueError("Unexpected archive")
        for key in keys:
            path = root / "test" / (key + ".png")
            im = read(path)
            shape = im.shape[:2]
            mask = unpack(f.read((shape[0] * shape[1] + 7) // 8), shape)
            base = chain.predict(im, mask.copy())
            truth = (
                np.zeros(shape, bool)
                if path.parent.name == "good"
                else load_mask(root, path.parent.name, path, shape)
            )
            if score(mask, truth) != original[key] or score(base, truth) != before[key]:
                raise ValueError((name, key, score(base, truth), before[key]))
            if base.any():
                v = votes(strips, im, base)
                if (v[base] != 0).any():
                    raise ValueError("Interior vote")
                rows[key] = [
                    np.bincount(z, minlength=16)[1:].tolist()
                    for z in (v.ravel(), v[truth])
                ]
        if f.read(1):
            raise ValueError("Trailing mask data")
    return name, rows


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    i = int(sys.argv[1])
    print(json.dumps(check(list(map(Path, sys.argv[2:])), i), separators=(",", ":")))

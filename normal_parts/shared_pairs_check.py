"""Use identical weights on five collections with two excluded from encoder fitting."""

import json
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .conserved import encode, learn
from .conserved_check import load
from .data import read
from .shared_pairs import Alarm, Pairs
from .warning_cache import score


def run(roots, seed):
    source = [load(sorted((root / "train/good").glob("*.png"))) for root in roots[:3]]
    encoder = learn(source, seed)

    def bank(paths):
        return torch.from_numpy(encode(encoder, load(paths)))

    for i, root in enumerate(roots):
        train = (
            torch.from_numpy(encode(encoder, source[i]))
            if i < 3
            else bank(sorted((root / "train/good").glob("*.png")))
        )
        model = Pairs(train)
        valid = bank(sorted((root / "validation/good").glob("*.png")))
        calibration = model.fields(valid)
        rule = Alarm(calibration)
        paths = sorted((root / "test").glob("*/*.png"))
        fields = model.fields(bank(paths))
        rows = {}
        for path, values in zip(paths, fields, strict=True):
            shape = read(path).shape[:2]
            truth = (
                load_mask(root, path.parent.name, path, shape)
                if path.parent.name != "good"
                else np.zeros(shape, bool)
            )
            rows[path.parent.name + "/" + path.stem] = [
                int(truth.sum()),
                {
                    name: score(mask, truth)[1:]
                    for name, mask in rule.masks(values, shape)
                    if mask.any()
                },
            ]
        yield [
            root.name,
            seed,
            model.source.tolist(),
            model.trust.tolist(),
            calibration.mean((0, 2, 3)).tolist(),
            rows,
        ]


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    for result in run(list(map(Path, sys.argv[2:])), int(sys.argv[1])):
        print(json.dumps(result, allow_nan=False, separators=(",", ":")), flush=True)

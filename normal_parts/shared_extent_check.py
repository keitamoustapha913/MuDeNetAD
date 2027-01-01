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
from .shared_extent import features, fit, predict, simulate
from .shared_windows import Windows
from .warning_cache import score


def run(roots, seed):
    source = [load(sorted((root / "train/good").glob("*.png"))) for root in roots[:3]]
    enc = learn(source, seed)

    def bank(paths):
        return torch.from_numpy(encode(enc, load(paths)))

    groups = []
    models = []
    gen = torch.Generator().manual_seed(seed)
    for i, root in enumerate(roots):
        train = (
            torch.from_numpy(encode(enc, source[i]))
            if i < 3
            else bank(sorted((root / "train/good").glob("*.png")))
        )
        valid = bank(sorted((root / "validation/good").glob("*.png")))
        model = Windows(train, valid)
        if i < 3:
            for _ in range(3):
                changed, mask = simulate(valid, gen)
                groups.append((features(model.fields(changed)), mask))
            models.append(model)
            if i < 2:
                continue
            networks = [fit(groups, seed, c) for c in (False, True)]
        else:
            models = [model]
        for folder, detector in zip(
            roots[:3] if i == 2 else [root], models, strict=True
        ):
            paths = sorted((folder / "test").glob("*/*.png"))
            fields = detector.fields(bank(paths))
            maps = [predict(net, fields).numpy() for net in networks]
            rows = {}
            for j, path in enumerate(paths):
                shape = read(path).shape[:2]
                truth = (
                    load_mask(folder, path.parent.name, path, shape)
                    if path.parent.name != "good"
                    else np.zeros(shape, bool)
                )
                masks = [cv.resize(values[j], shape[::-1]) > 0.5 for values in maps]
                rows[path.parent.name + "/" + path.stem] = [
                    int(truth.sum()),
                    *[score(m, truth)[1:] for m in masks],
                ]
            yield folder.name, seed, rows


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    for row in run(list(map(Path, sys.argv[2:])), int(sys.argv[1])):
        print(json.dumps(row, separators=(",", ":")), flush=True)

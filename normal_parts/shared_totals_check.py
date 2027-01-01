"""Fit a shared additive model and test it without any upstream masks."""

import json
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .conserved import Conserved, encode, learn
from .conserved_check import load
from .data import read
from .shared_totals import Projection, Reference, fit, stability
from .warning_cache import score


def run(roots, seed, *, sources=5):
    if (
        len(roots) != 5
        or len({root.resolve() for root in roots}) != 5
        or sources not in (3, 5)
    ):
        raise ValueError("Expected five collections and three or five source groups")
    photos = [load(sorted((root / "train/good").glob("*.png"))) for root in roots]
    encoder = learn(photos[:sources], seed)
    train = [torch.from_numpy(encode(encoder, x)) for x in photos]
    refs = [Reference(x) for x in train]
    groups = [ref.inputs(x).sum(2) for x, ref in zip(train, refs, strict=True)]
    nets = {
        kind: fit(groups[:sources], seed, kind == "shuffled")
        for kind in ("intact", "shuffled")
    }
    for root, x, ref in zip(roots, train, refs, strict=True):
        v = torch.from_numpy(
            encode(encoder, load(sorted((root / "validation/good").glob("*.png"))))
        )
        baseline = Conserved(x.numpy(), v.numpy())
        models = {}
        diag = {}
        for name, net in nets.items():
            maps = ref.maps(net, x)
            models[name] = Projection(maps, ref.maps(net, v))
            diag[name] = [stability(maps).tolist(), models[name].ratios.tolist()]
        rows = {}
        paths = sorted((root / "test").glob("*/*.png"))
        samples = torch.from_numpy(encode(encoder, load(paths)))
        output = {k: ref.maps(net, samples) for k, net in nets.items()}
        for i, path in enumerate(paths):
            shape = read(path).shape[:2]
            truth = (
                load_mask(root, path.parent.name, path, shape)
                if path.parent.name != "good"
                else np.zeros(shape, bool)
            )
            row = {
                "linear_" + key: score(m, truth)[1:]
                for key, m in baseline.predict(samples[i].numpy(), shape).items()
            }
            for name, model in models.items():
                for kind, mask in model.predict(output[name][i]):
                    full = cv.resize(mask.astype("f"), shape[::-1]) > 0.5
                    row[name + "_" + kind] = score(full, truth)[1:]
            rows[path.parent.name + "/" + path.stem] = [int(truth.sum()), row]
        yield [root.name, seed, diag, rows]


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    for result in run(
        list(map(Path, sys.argv[2:7])),
        int(sys.argv[1]),
        sources=int(sys.argv[7]) if len(sys.argv) > 7 else 5,
    ):
        print(json.dumps(result, allow_nan=False, separators=(",", ":")), flush=True)

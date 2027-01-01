"""Reproduce the healthy training and compare with frozen input predictions."""

import base64
import gzip
import json
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .data import load_normals, read
from .shared_flex import FlexReview
from .shared_flex_report import selected
from .shared_outline import fit, recentered, refine, samples, threshold, validation
from .shared_outline_color import FragmentColor
from .shared_outline_transfer import mixed_train
from .warning_cache import score


def propose(net, alt, joint, color, im, m):
    if not 0 < m.sum() < m.size * 0.1:
        return {}
    predictions = {
        "threshold": threshold(im, m),
        "net": refine(net, im, m),
        "recrop": refine(alt, im, m),
        "mixed": refine(joint, im, m),
    }
    if color is not None:
        for key, scale in [("loose", 0.5), ("selected", 1), ("strict", 1.5)]:
            predictions[key] = color.refine(im, m, percentile_scale=scale)
    return {k: v for k, v in predictions.items() if not np.array_equal(v, m)}


def measure(root, seed, paths):
    train = load_normals(root / "train/good")
    valid = load_normals(root / "validation/good")
    model = FlexReview.learn(train, valid, seed)
    bank = list(samples(train[::2]))
    val = list(samples(valid))
    net = fit(bank, seed)
    print(
        "regions",
        len(bank),
        validation(val, net),
        recentered(val, net),
        file=sys.stderr,
    )
    alt = fit(bank, seed, recrop=True)
    joint = fit(mixed_train(paths), seed, recrop=True)
    color = FragmentColor.learn(train)
    expected = selected(seed)[root.name].copy()
    rows = {}
    for p in sorted((root / "test").glob("*/*.png")):
        im = read(p)
        prior = model.predict(im)
        g = p.parent.name
        key = g + "/" + p.stem
        result = propose(net, alt, joint, color, im, prior)
        truth = load_mask(root, g, p, prior.shape) if g != "good" else prior & False
        if expected.pop(key) != score(prior, truth):
            raise ValueError(f"Prior mismatch {key}")
        rows[key] = {k: score(a, truth)[1:] for k, a in result.items()}
    if expected:
        raise ValueError("Missing predictions")
    return [root.name, seed, rows]


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    seed = int(sys.argv[2])
    data = measure(Path(sys.argv[1]), seed, list(map(Path, sys.argv[3:8])))
    if "--verify" in sys.argv:
        path = Path(f"shared_outline_{seed}.txt")
        if json.loads(gzip.decompress(base64.b64decode(path.read_bytes()))) != data:
            raise ValueError("Outline mismatch")
        print(seed, len(data[2]))
    else:
        print(
            base64.b64encode(
                gzip.compress(json.dumps(data, separators=(",", ":")).encode(), mtime=0)
            ).decode()
        )

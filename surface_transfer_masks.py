"""Record sparse positive predictions for agreement across different surface fits."""

import base64
import json
import sys
import zlib
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from curved_consensus import eligible
from normal_parts.data import load_normals, read
from normal_parts.site_exposure import discover, downsample, fit
from surface_transfer import MODES, models


def encode(mask):
    return base64.b64encode(zlib.compress(np.packbits(mask).tobytes())).decode("ascii")


def decode(record, shape):
    raw = zlib.decompress(base64.b64decode(record, validate=True))
    n = int(np.prod(shape))
    if len(raw) != (n + 7) // 8:
        raise ValueError("Incorrect shape")
    return np.unpackbits(np.frombuffer(raw, "B"))[:n].reshape(shape).astype(bool)


def check(root, seed):
    train, valid = [load_normals(root / s / "good") for s in ("train", "validation")]
    support = discover(fit(downsample(train), seed), train)
    if support is None:
        return [root.name, seed, None]
    nets = list(models(support, train, valid, seed, MODES))
    del train, valid
    keys = eligible(root.name)
    shape = read(root / "test" / (keys[0] + ".png")).shape[:2]
    predictions = {}
    for key in keys:
        im = read(root / "test" / (key + ".png"))
        if im.shape[:2] != shape:
            raise ValueError("Frame changed")
        blank = np.zeros(shape, bool)
        results = [net.predict(im, blank) for net in nets]
        if any(m.any() for m in results):
            predictions[key] = [encode(m) if m.any() else None for m in results]
    return [root.name, seed, [shape, keys, [net.limit for net in nets], predictions]]


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    for s in map(int, sys.argv[2:]):
        print(json.dumps(check(Path(sys.argv[1]), s), allow_nan=False), flush=True)

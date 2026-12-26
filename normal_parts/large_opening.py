"""Estimate unusually large closed components independently of the current vote."""

import json
import lzma
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from .data import load_normals, read
from .opening_scan import openings
from .radial_profile import confidence, learn, measure, profile, trace
from .warning_cache import pack, paths


def candidates(image):
    gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
    for center, area, mask, _ in openings(image, np.percentile(gray, 40) + 10):
        radius = np.sqrt(area / np.pi)
        # Inscribed-to-equivalent radius ratio penalizes irregular gaps between adjacent parts.
        inner = cv.distanceTransform(np.pad(mask, 1), cv.DIST_L2, 5).max()
        yield center, radius, min(1.0, float(inner / radius))


def region(gray, center, radius, measurements):
    _, slope, coords = profile(gray, center, radius)

    def fill(signal, start, scale):
        ids = trace(signal, start, scale)
        poly = np.rint(coords[np.arange(len(ids)), ids]).astype(np.int32)
        return cv.fillPoly(np.zeros_like(gray), [poly], 1) > 0

    inner = fill(slope, measurements[0], 8)
    outer = fill(-slope, measurements[1], 40)
    return outer & ~inner


class LargeOpening:
    def __init__(self, net):
        self.net = net

    def strongest(self, im):
        gray = cv.cvtColor(im, cv.COLOR_BGR2GRAY)
        best = 0.0
        selected = None
        for c, r, f in sorted(candidates(im), key=lambda p: p[1] * p[2], reverse=True):
            if r * f <= best:
                break
            v = measure(gray, c, r)
            score = r * f * confidence(self.net, v)
            if score > best:
                best = score
                selected = (c, r, v)
        return best, selected

    @classmethod
    def learn(cls, train, val, seed):
        net = learn(train, seed)
        if net is None:
            return None
        obj = cls(net)
        obj.limits = [
            max(obj.strongest(im)[0] for im in images) for images in (val, train)
        ]
        return obj

    def predict(self, im):
        score, args = self.strongest(im)
        if args is None or score <= max(self.limits):
            return np.zeros(im.shape[:2], bool)
        return region(cv.cvtColor(im, cv.COLOR_BGR2GRAY), *args)


def run(root, seed):
    model = LargeOpening.learn(
        load_normals(root / "train/good"), load_normals(root / "validation/good"), seed
    )
    data = {}
    for path in paths(root):
        im = read(path)
        score, args = model.strongest(im)
        if score <= min(model.limits):
            continue
        band = region(cv.cvtColor(im, cv.COLOR_BGR2GRAY), *args)
        data[path.parent.name + "/" + path.stem] = [score, pack(band).hex()]
    return {"limits": model.limits, "images": data}


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    seed = int(sys.argv[1])
    record = run(Path(sys.argv[2]), seed)
    with lzma.open(Path(sys.argv[3]) / f"opening_{seed}.json.xz", "xt") as f:
        json.dump(record, f, allow_nan=False)

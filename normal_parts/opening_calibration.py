"""Calibrate neural peaks after checking the evidence inside each candidate."""

import json
import lzma
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from .data import load_normals
from .fine_surface_check import evaluate_detector
from .local_break import reduce
from .opening_evidence import evidence, limits
from .opening_scan import OpeningScan, discover, train_net


class ConditionalOpening:
    def __init__(self, model, thresholds, sizes):
        self.model = model
        self.limits = {"thresholds": thresholds.tolist(), "sizes": sizes}

    def proposals(self, image):
        (labels, mass, p), _ = self.model.score(image)
        gray = cv.cvtColor(reduce(image), cv.COLOR_BGR2GRAY)
        low, high = self.limits["sizes"]
        for i in np.flatnonzero(mass):
            region = labels == i
            part = cv.resize(region.astype("f"), image.shape[1::-1]) > 0.5
            mask = cv.resize(
                np.uint8(part), gray.shape[::-1], interpolation=cv.INTER_NEAREST
            )
            size = int(mask.sum())
            if not size or (evidence(gray, mask) > self.limits["thresholds"]).sum() < 2:
                continue
            yield float(p[region].max()), low <= size <= high, part

    @classmethod
    def learn(cls, train, val, seed):
        images = [reduce(im) for im in train]
        samples = discover(images)
        if not samples:
            return None
        with torch.random.fork_rng(devices=[]):
            net = train_net(images, samples, seed, 800, mine=True)
        sizes = [int(x[2]) for x in samples]
        model = cls(
            OpeningScan(net, 0.625), limits(train)[-1], [min(sizes), max(sizes)]
        )
        for group, ims in (("train", train), ("val", val)):
            peaks = [
                (peak, peak if plausible else 0.5)
                for im in ims
                for peak, plausible, _ in model.proposals(im)
            ]
            model.limits[group] = np.max([(0.5, 0.5), *peaks], axis=0).tolist()
        return model

    def masks(self, image):
        out = {}
        for peak, plausible, mask in self.proposals(image):
            for split in ("train", "val"):
                broad, narrow = self.limits[split]
                for method, keep in (
                    ("all", peak > broad),
                    ("size", plausible and peak > narrow),
                ):
                    if keep:
                        key = f"{split}_{method}"
                        out[key] = out.get(key, False) | mask
        return out


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    seed = int(sys.argv[1])
    root = Path(sys.argv[2])
    model = ConditionalOpening.learn(
        *(load_normals(root / group / "good") for group in ("train", "validation")),
        seed,
    )
    report = evaluate_detector(root, model)
    with lzma.open(Path(sys.argv[3]) / f"{seed}.json.xz", "xt") as stream:
        json.dump(report, stream, allow_nan=False)

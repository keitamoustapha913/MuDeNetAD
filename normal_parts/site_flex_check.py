"""Refit the two neural predictions and test on unseen simulated rim views."""

import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from .data import load_normals, read
from .extent_mass_results import read as archive
from .site_bruise_check import recount
from .site_flex import Flex, simulate


@torch.no_grad()
def probe(detector, val):
    model = detector.detector.model
    z = np.stack([model.observe(im)[1][: model.count] for im in val])
    x = torch.from_numpy(z.reshape(-1, 128, 18)) / 128 - 1
    reports = {}
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(101)
        for tag, low, high in [("mild", 2, 6), ("strong", 6, 11)]:
            b, _, shift = simulate(x, 2048, low, high)
            truth = shift > 1
            reports[tag] = {}
            for s, (side, extent) in detector.nets.items():
                yes = side(b[:, :8]) > 0
                pred = yes & (extent(b) > 0)
                reports[tag][str(s)] = [
                    int(yes[::2].sum()),
                    int(yes[1::2].sum()),
                    int((pred & truth).sum()),
                    int(pred.sum()),
                    int(truth.sum()),
                ]
    return reports


def collect(roots):
    data = {}
    for root in roots:
        train, val = [load_normals(root / g / "good") for g in ("train", "validation")]
        detector = Flex.learn(train, val)
        data[root.name] = None
        print(root.name, detector is not None, flush=True)
        if detector is not None:
            rows = {
                s: {
                    t: {}
                    for t in ("extent", "side", "both", "repeat", "third", "fourth")
                }
                for s in ("42", "7")
            }
            for p in sorted(root.glob("test/*/*.png")):
                for seed, tag, mask in detector.options(read(p)):
                    rows[seed][tag].update(recount([p], root, [mask]))
            rows["probe"] = probe(detector, val)
            data[root.name] = rows
    return data


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    if collect(map(Path, sys.argv[1:])) != archive("site_flex"):
        raise ValueError("Different bend predictions")

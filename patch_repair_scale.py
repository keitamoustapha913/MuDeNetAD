"""Standardize scores with local normal statistics before combining them."""

import json
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from patch_repair_check import check


class Scale:
    def __init__(self, net, train):
        self.net = net
        # A small normal bank estimates scale. Keep validation for peak calibration.
        rows = [
            net.maps(im)
            for im in train[
                np.linspace(0, len(train) - 1, min(len(train), 64), dtype=int)
            ]
        ]
        self.stats = {}
        for name in ("position32", "position64", "count32"):
            bank = np.stack([r[name] for r in rows])
            std = bank.std(0)
            self.stats[name] = (
                bank.mean(0),
                np.maximum(std, max(float(np.median(std)), 1e-5)),
            )

    def maps(self, image):
        raw = self.net.maps(image)
        scaled = {
            name: (raw[name] - mean) / std for name, (mean, std) in self.stats.items()
        }
        count = scaled["count32"]
        return {
            "count32": raw["count32"],
            "scaled": count,
            "position32": scaled["position32"],
            "sum32": scaled["position32"] + count,
            "position64": scaled["position64"],
            "sum64": scaled["position64"] + cv.resize(count, (64, 64)),
        }


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    for seed in (42, 7):
        print(
            json.dumps(
                check(Path(sys.argv[1]), seed, Scale),
                allow_nan=False,
                separators=(",", ":"),
            ),
            flush=True,
        )

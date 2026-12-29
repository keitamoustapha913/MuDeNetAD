"""Compare component frames and scoring rules without prior inventory masks."""

import argparse
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from .data import load_normals
from .site_aligned_support import Registration
from .site_border_link import BorderLink
from .site_fine_transfer import evaluate
from .site_part_detail import PartDetail


class DirectDetail(PartDetail):
    """Use standardized fine detail in place of neural scores."""

    def fields(self, row):
        for label, tile, matrix in row:
            if label in self.models:
                yield self.models[label].strength(tile), matrix


class Standalone:
    def __init__(self, bridge, model, peak=False):
        self.bridge = bridge
        self.model = model
        self.peak = peak

    def predict(self, image, prior):
        if not self.peak:
            return self.model.predict(self.bridge, image, prior)
        im = self.bridge.orient(image)
        out = np.zeros(im.shape[:2], bool)
        for label, tile, matrix in self.model.tiles(im, self.bridge):
            if label not in self.model.models:
                continue
            mask = self.model.models[label].predict(
                tile, np.zeros(tile.shape[:2], bool)
            )
            out |= (
                cv.warpAffine(
                    mask.astype(np.uint8),
                    matrix,
                    out.shape[::-1],
                    flags=cv.INTER_NEAREST,
                )
                > 0
            )
        return out.T if self.bridge.axis else out


def compare(root, seed):
    train = load_normals(root / "train/good")
    validation = load_normals(root / "validation/good")
    pair = BorderLink.learn(train, validation, seed)
    if pair is None:
        raise ValueError("No paired supports discovered")
    bridge = pair.bridge
    reg = Registration.learn(train, bridge)
    for name, cls, mode in (
        ("coarse", PartDetail, "coarse"),
        ("direct", DirectDetail, "aligned"),
        ("aligned", PartDetail, "aligned"),
    ):
        model = cls.learn(bridge, train, validation, seed, mode, reg)
        if model is None:
            raise ValueError("No repeated support type available for calibration")
        for peak in [False, True] if name == "aligned" else [False]:
            standalone = Standalone(bridge, model, peak)
            for row in evaluate(root, standalone):
                print(seed, "peak" if peak else name, *row, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    compare(args.root, args.seed)

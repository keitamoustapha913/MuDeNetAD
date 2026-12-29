"""Measure validation selection and separate held-out synthetic radial marks."""

import argparse
from pathlib import Path

import cv2 as cv
import torch

from .data import load_normals
from .site_radial_cut import RadialCut, calibration_hits, strips


def probe(root):
    train, validation, test = [
        load_normals(root / split / "good") for split in ("train", "validation", "test")
    ]
    for seed in (42, 7):
        model = RadialCut.learn(train, validation, seed)
        if model is None:
            print(root.name, seed, "abstain")
            continue
        for split, images, edit_seed in [
            ("validation", validation, 83),
            ("test", test, 593),
        ]:
            parts = strips(images, model.support)
            hits, total = calibration_hits(model.net, parts, model.limits, edit_seed)
            print(
                root.name,
                seed,
                split,
                len(parts),
                total,
                model.offset,
                hits.tolist(),
                flush=True,
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    probe(parser.parse_args().root)

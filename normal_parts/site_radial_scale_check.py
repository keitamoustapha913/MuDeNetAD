"""Refit the full inventory predictor and compare enlarged-part outlines."""

import argparse
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from . import site_inventory_check as base
from .site_radial_scale import scan_scales, segment


def check(root, seed):
    train = base.load_normals(root / "train/good")
    validation = base.load_normals(root / "validation/good")
    detector = base.Inventory.learn(
        train,
        validation,
        seed,
        patterns=True,
        presence=True,
        motion=True,
        local=True,
        partial=True,
        unseen=True,
        interior=True,
        bare_ends=True,
        arc_search=True,
        radial_scale="learned",
    )
    if detector is None or detector.radial_scale is None:
        print(root.name, seed, "no radial band")
        return
    review, detector.radial_scale = detector.radial_scale, None
    print(seed, "limit", review.limit, flush=True)
    reports = {"incoming": [], "direct": [], "learned": []}
    for group in ("good", "logical_anomalies", "structural_anomalies"):
        paths = sorted((root / "test" / group).glob("*.png"))
        if not paths:
            raise ValueError(f"No test photos in {root}/test/{group}")
        for path in paths:
            image = base.read(path)
            prior = detector.predict(image)
            options = dict.fromkeys(reports, prior)
            peaks = scan_scales(image, detector.model.compact, review.radii)
            best = peaks[peaks[:, 0].argmax()]
            if best[0] > review.limit:
                print(seed, group, path.stem, best)
                for name, net in (("direct", None), ("learned", review.net)):
                    mask = segment(image, best[2:], net, review.radii)
                    if mask.any():
                        options[name] = mask
            truth = (
                np.zeros_like(prior)
                if group == "good"
                else base.load_mask(root, group, path, prior.shape)
            )
            if group != "good" and not truth.any():
                raise ValueError(f"Empty annotation for {path}")
            for name, m in options.items():
                reports[name].append(
                    (group, int(m.sum()), int(truth.sum()), int((m & truth).sum()))
                )
    for name, data in reports.items():
        print(root.name, seed, name, base.metrics(data), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    for seed in (42, 7):
        check(args.root, seed)

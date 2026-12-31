"""Fit and run the seven post-alignment checks on images without replay data."""

import argparse
from dataclasses import dataclass
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from . import (
    edge_agreement,
    item_indent,
    item_peel,
    pair_compatibility,
    panel_displacement,
    part_displacement,
)
from .data import load_normals, read
from .path_material import MaterialPath
from .pose_shortfall import SEEDS
from .site_recess import Recess


@dataclass
class Review:
    shape: tuple
    stages: tuple
    edge: Recess | None
    calibration: np.ndarray

    @classmethod
    def fit(cls, train, valid, *, seeds=SEEDS):
        if (
            train.ndim != 4
            or train.shape[3] != 3
            or train.shape[1:] != valid.shape[1:]
            or train.dtype != np.uint8
            or valid.dtype != np.uint8
            or not len(train)
            or not len(valid)
        ):
            raise ValueError(
                "Expected matching, nonempty batches of uint8 BGR photographs"
            )
        seeds = tuple(seeds)
        pairs = pair_compatibility.Inspector.fit(train, valid, seeds=seeds)
        parts = part_displacement.Inspector.fit(train, valid, seeds=seeds)
        panels = panel_displacement.Inspector.fit(train, valid, seeds=seeds)
        banks = list(item_indent.banks(train, valid))
        dents = item_indent.fit(banks)
        peels = item_peel.fit(banks)
        models = {}
        for seed in seeds:
            path = MaterialPath.learn(train, valid, seed)
            edge = Recess.learn(train, valid, seed)
            calibration = (
                edge_agreement.simulations(edge, valid, 17)
                if edge is not None
                else np.empty((0, 3))
            )
            checks = [
                ("path", path),
                ("pair", pairs.get(seed)),
                ("part", parts.get(seed)),
                ("dent", dents),
                ("panel", panels.get(seed)),
                ("peel", peels),
            ]
            stages = tuple((name, model) for name, model in checks if model)
            models[seed] = cls(train.shape[1:3], stages, edge, calibration)
        return models

    @classmethod
    def learn(cls, root):
        return cls.fit(
            load_normals(root / "train/good"), load_normals(root / "validation/good")
        )

    def fill(self, image, prior):
        """Keep all earlier warnings when used as the last composition check."""
        return prior if prior.any() else self.predict(image, prior)

    def predict(self, image, prior=None):
        if image.shape != (*self.shape, 3) or image.dtype != np.uint8:
            raise ValueError(
                "Expected a uint8 BGR photograph at the training resolution"
            )
        if prior is None:
            prior = np.zeros(self.shape, bool)
        if prior.shape != self.shape or prior.dtype != np.bool_:
            raise ValueError("Expected a boolean prior on the same pixel grid")
        for name, model in self.stages:
            if prior.any():
                break
            if name == "dent":
                prior = item_indent.predict(image, prior, model)
            elif name == "peel":
                prior = item_peel.predict(image, prior, model)
            else:
                prior = model.predict(image, prior)
        return edge_agreement.predict(self.edge, image, prior, self.calibration)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("image", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--prior", type=Path)
    parser.add_argument("--seed", type=int, choices=SEEDS, default=42)
    args = parser.parse_args()
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    image = read(args.image)
    prior = None
    if args.prior:
        raw = cv.imread(str(args.prior), cv.IMREAD_UNCHANGED)
        if raw is None or raw.ndim != 2 or not np.isin(raw, [0, 255]).all():
            parser.error("Expected a single-channel 0/255 prior mask")
        prior = raw > 0
    model = Review.learn(args.root)[args.seed]
    mask = model.predict(image, prior)
    ok, encoded = cv.imencode(".png", np.uint8(mask) * 255)
    if not ok:
        raise ValueError("Could not encode output")
    with args.output.open("xb") as f:
        f.write(encoded.tobytes())


if __name__ == "__main__":
    main()

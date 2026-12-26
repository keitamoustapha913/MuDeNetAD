"""Test retaining a separate surface warning when reviewing inventory landmarks."""

import json
import lzma
import sys
from pathlib import Path

import cv2 as cv
import torch

from localization_metrics import load_mask

from .anchor_review import AnchorReview
from .data import load_normals, read
from .paired_detail import DetailInspector
from .spatial_tip import find_stage
from .warning_cache import pack, paths, score


class IndependentWarning(AnchorReview):
    changed = False

    def predict(self, image):
        self.changed = False
        prior = self.prior.predict(image)
        if self.stage is None:
            return prior
        candidate = self.review(image, prior)
        if candidate is prior or not prior.any():
            return candidate
        inventory = self.stage.joint.composition.predict(image)
        if (inventory & prior).any():
            return candidate
        self.changed = True
        return prior


def run(root, cache, seed):
    model = DetailInspector.learn(
        load_normals(root / "train/good"), load_normals(root / "validation/good"), seed
    )
    review = find_stage(model, AnchorReview)
    if review is None or review.stage is None:
        raise ValueError("No landmark review")
    trial = IndependentWarning(review.prior, review.stage, review.limit)
    rows = {}
    with lzma.open(cache / f"{seed}.bin.xz", "rb") as stream:
        for path in paths(root):
            im = read(path)
            review.predict = trial.predict
            new = model.predict(im)
            del review.predict
            old = model.predict(im) if trial.changed else new
            raw = pack(old)
            if stream.read(len(raw)) != raw:
                raise ValueError(f"Different baseline on {path}")
            if trial.changed:
                truth = (
                    load_mask(root, path.parent.name, path, old.shape)
                    if path.parent.name != "good"
                    else old & False
                )
                rows[path.parent.name + "/" + path.stem] = [
                    score(old, truth),
                    score(new, truth),
                    pack(old ^ new).hex(),
                ]
        if stream.read(1):
            raise ValueError("Trailing masks")
    return rows


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    seed = int(sys.argv[1])
    rows = run(Path(sys.argv[2]), Path(sys.argv[3]), seed)
    with lzma.open(Path(sys.argv[4]) / f"guard_{seed}.json.xz", "xt") as f:
        json.dump(rows, f)

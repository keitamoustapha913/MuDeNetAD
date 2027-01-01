"""Confirm fine color shifts against both channel models and healthy extremes."""

import json
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from context_density import project, select
from context_tint_pair import PairedTint
from localization_metrics import load_mask
from normal_parts.data import read
from normal_parts.warning_cache import score


class Confirmed(PairedTint):
    def calibrate(self, train):
        self.expanded = np.array([peak for peak, _ in self.limits])
        for im in train:
            self.expanded = np.maximum(
                self.expanded, [field.max() for field in self.scores(self.models, im)]
            )

    def alternatives(self, im):
        a, b, c, d = self.scores(self.models, im)
        masks = [
            select(f, peak, level)
            for f, (peak, level) in zip((a, b, c, d), self.limits, strict=True)
        ]
        fine, tint, _, _ = masks
        agree = fine & tint
        if not agree.any():
            return {}
        boosted = a.max() > self.expanded[0] and b.max() > self.expanded[1]
        scales = (agree & masks[3]).any()
        choices = {"agree": agree}
        if boosted:
            choices["expanded"] = agree
        if scales:
            choices["scales"] = agree
        if boosted or scales:
            choices["either"] = agree
        return {k: project(m, im.shape[:2]) for k, m in choices.items()}

    def refine(self, im, prior, method):
        if prior.any():
            return prior
        return self.alternatives(im).get(method, prior)


def check(root):
    def healthy(split):
        return (read(p) for p in sorted((root / split / "good").glob("*.png")))

    model = Confirmed.learn(healthy("train"), healthy("validation"))
    model.calibrate(healthy("train"))
    rows = {k: {} for k in ("agree", "expanded", "scales", "either")}
    for path in sorted((root / "test").glob("*/*.png")):
        im = read(path)
        proposals = model.alternatives(im)
        if not proposals:
            continue
        key = path.parent.name + "/" + path.stem
        target = (
            np.zeros(im.shape[:2], bool)
            if path.parent.name == "good"
            else load_mask(root, path.parent.name, path, im.shape[:2])
        )
        for name, mask in proposals.items():
            rows[name][key] = score(mask, target)
    return root.name, model.limits, model.expanded.tolist(), rows


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    print(json.dumps(check(Path(sys.argv[1])), separators=(",", ":"), allow_nan=False))

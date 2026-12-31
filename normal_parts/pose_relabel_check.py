"""Measure axial substitution proposals with and without healthy calibration."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from . import pose_shortfall as ps
from .length_continuity import prepare_sample
from .pose_exchange import Revision
from .pose_relabel import Relabel
from .pose_support import Support


def measure(root):
    train = [ps.read(p) for p in sorted(root.glob("train/good/*.png"))[::3]]
    data = prepare_sample(train, paired=False)
    if data is None:
        return None
    valid = [ps.read(p) for p in sorted(root.glob("validation/good/*.png"))]
    trained = ps.learn_prepared(data, valid)
    if trained is None:
        return None
    revision = Revision.fit(data, trained, valid=valid)
    support = Support.select(revision, data, valid, trained[3])
    check = Relabel.fit(revision, support, train + valid, trained[2] + trained[3])
    if check is None:
        return None
    report = {
        "limits": {s: v.tolist() for s, v in check.limits.items()},
        "calibrated": {"images": {}},
        "raw": {"images": {}},
    }
    for group in ps.GROUPS:
        for path in sorted((root / "test" / group).glob("*.png")):
            image = ps.read(path)
            row = revision.observe(image)
            pair = check.propose(image, row, calibrated=False)
            if pair is None:
                continue
            blank = np.zeros(image.shape[:2], bool)
            masks = {s: revision.model.predict(pair, blank.copy(), s) for s in ps.SEEDS}
            accepted = check.propose(image, row) is not None
            truth = (
                blank
                if group == "good"
                else load_mask(root, group, path, image.shape[:2])
            )
            key = group + "/" + path.stem
            counts = {s: ps.count(mask, truth) for s, mask in masks.items()}
            report["raw"]["images"][key] = counts
            if accepted:
                report["calibrated"]["images"][key] = counts
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    args = parser.parse_args()
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    print(
        json.dumps(
            {r.name: measure(r) for r in args.roots},
            separators=(",", ":"),
            allow_nan=False,
        )
    )

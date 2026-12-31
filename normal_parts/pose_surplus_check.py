"""Recount surplus predictions with controls for count and outline selection."""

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
from .pose_surplus import Surplus


def measure(root):
    train = [ps.read(p) for p in sorted(root.glob("train/good/*.png"))[::3]]
    data = prepare_sample(train, paired=False)
    if data is None:
        return None
    valid = [ps.read(p) for p in sorted(root.glob("validation/good/*.png"))]
    trained = ps.learn_prepared(data, valid)
    if trained is None:
        return None
    detector = Surplus.fit(
        Revision.fit(data, trained, valid=valid), trained[2] + trained[3]
    )
    return recount(detector, root)


def recount(detector, root):
    result = {}
    for group in ps.GROUPS:
        for path in sorted((root / "test" / group).glob("*.png")):
            im = ps.read(path)
            row = detector.revision.observe(im)
            proposals = detector.candidates(im, row, confirm=False)
            if not proposals:
                continue
            constant = detector.candidates(im, row, confirm=False, constant=True)
            confirmed = bool(detector.candidates(im, row))
            truth = (
                np.zeros(im.shape[:2], bool)
                if group == "good"
                else load_mask(root, group, path, im.shape[:2])
            )
            result[group + "/" + path.stem] = [
                confirmed,
                {
                    str(s): [
                        ps.count(constant[s], truth),
                        ps.count(proposals[s], truth),
                    ]
                    for s in ps.SEEDS
                },
            ]
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    args = parser.parse_args()
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    print(json.dumps({r.name: measure(r) for r in args.roots}, separators=(",", ":")))

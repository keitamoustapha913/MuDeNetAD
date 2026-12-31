"""Compare shortened part proposals before and after common end alignment."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from . import pose_shorter as shorter
from . import pose_shortfall as ps
from .length_continuity import prepare_sample
from .pose_exchange import Revision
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
    if support is None:
        return None
    model = revision.model
    thresholds = {}
    for align in (False, True):
        thresholds[align] = shorter.limits(
            shorter.observations(im, r, revision, support, align=align)
            for im, r in zip(valid, trained[3], strict=True)
        )
    if thresholds[True] is None:
        return None
    report = {
        "budget": float(model.span * sum(model.sizes[k] for k in model.inventory)),
        "limits": {
            str(k): [int(v[0]), float(v[1])] if v else None
            for k, v in thresholds.items()
        },
        "original": {},
        "unchecked": {},
        "aligned": {},
    }
    for group in ps.GROUPS:
        for path in sorted((root / "test" / group).glob("*.png")):
            image = ps.read(path)
            row = revision.observe(image)
            truth = None
            for align in (False, True):
                pair = shorter.observations(image, row, revision, support, align=align)
                for name in ("aligned", "unchecked") if align else ("original",):
                    masks = shorter.proposals(
                        pair,
                        model,
                        thresholds[align],
                        image.shape[:2],
                        verify=name != "unchecked",
                    )
                    if not masks:
                        continue
                    if truth is None:
                        truth = (
                            np.zeros(image.shape[:2], bool)
                            if group == "good"
                            else load_mask(root, group, path, image.shape[:2])
                        )
                    report[name][group + "/" + path.stem] = {
                        s: ps.count(mask, truth) for s, mask in masks.items()
                    }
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

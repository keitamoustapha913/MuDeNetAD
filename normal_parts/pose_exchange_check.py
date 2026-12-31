"""Measure standalone replacement outlines before checking prior areas."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from . import pose_shortfall as ps
from .length_continuity import prepare_sample
from .logical_scan_check import count
from .pose_exchange import Revision, comparable


def measure(root, *, offsets=True, calibrate=False):
    train = [ps.read(p) for p in sorted(root.glob("train/good/*.png"))[::3]]
    data = prepare_sample(train, paired=False)
    valid = [ps.read(p) for p in sorted(root.glob("validation/good/*.png"))]
    trained = ps.learn_prepared(data, valid)
    if trained is None:
        return None
    detector = Revision.fit(
        data, trained, valid=valid if offsets else None, calibrate=calibrate
    )
    result = {}
    for group in ps.GROUPS:
        for path in sorted((root / "test" / group).glob("*.png")):
            im = ps.read(path)
            masks = detector.candidates(im)
            if masks:
                shape = im.shape[:2]
                truth = (
                    np.zeros(shape, bool)
                    if group == "good"
                    else load_mask(root, group, path, shape)
                )
                result[group + "/" + path.stem] = {
                    str(s): count(mask, truth) for s, mask in masks.items()
                }
    return result


def compare(items, record, seed):
    rows = {k: (n, [m[-1], m[-1]]) for k, (n, m) in items.items()}
    for key, candidates in (record or {}).items():
        if key not in rows or candidates.keys() != set(map(str, ps.SEEDS)):
            raise ValueError("Unexpected exchange candidates")
        n, masks = rows[key]
        for total, h, a in candidates.values():
            if total != n or not 0 <= h <= min(n, a) or a > 640**2:
                raise ValueError("Invalid exchange counts")
        _, h, a = candidates[str(seed)]
        if comparable(masks[0][1], a):
            masks[1] = [h, a]
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    parser.add_argument("--without-offsets", action="store_true")
    parser.add_argument("--calibrate", action="store_true")
    args = parser.parse_args()
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    print(
        json.dumps(
            {
                r.name: measure(
                    r, offsets=not args.without_offsets, calibrate=args.calibrate
                )
                for r in args.roots
            },
            separators=(",", ":"),
        )
    )

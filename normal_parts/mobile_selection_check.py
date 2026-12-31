"""Compare inventory eligibility under natural and perturbed lighting."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from . import mobile_counts as mobile
from . import mobile_selection as selection
from .data import read


def gain(images, width, seed=986):
    rng = np.random.default_rng(seed)
    return np.stack(
        [
            np.clip(np.rint(im * rng.uniform(1 - width, 1 + width)), 0, 255).astype("B")
            for im in images
        ]
    )


def check_counts(images, cal, k):
    peaks = mobile.scan(cal[0], images, 6)
    count_ok = (peaks[:, :, 2] > cal[2]["threshold"]).sum(1) == k
    types = cal[1](mobile.patches(images, peaks)[:, :k]).argmax(2)
    counts = np.eye(cal[2]["classes"])[types].sum(1)
    correct = count_ok & (counts == cal[2]["expected"]).all(1)
    return {
        "photos": len(images),
        "count": int(count_ok.sum()),
        "inventory": int(correct.sum()),
    }


def measure(root, width):
    groups = [
        sorted((root / g / "good").glob("*.png")) for g in ("train", "validation")
    ]
    images = np.stack([mobile.gray_image(read(p)) for files in groups for p in files])
    if width:
        images = gain(images, width)
    n = len(groups[0])
    sample = images[: min(n, 64)]
    raw = mobile.discover(sample)
    view = selection.choose(sample, raw)
    record = {
        "raw": raw,
        "old_gate": raw[0] >= 0.6,
        "width": width,
        "validation": len(images) - n,
    }
    if view is None:
        return record
    record.update(selected=view.spec, reference=view.reference)
    x = np.stack([view.transform(im) for im in images])
    for seed in (42, 7):
        cal = selection.calibrate(x[:n], x[n:], view, seed)
        record[str(seed)] = None if cal is None else cal[2]
        if cal is not None:
            healthy = np.stack(
                [
                    mobile.gray_image(read(p))
                    for p in sorted((root / "test/good").glob("*.png"))
                ]
            )
            if width:
                healthy = gain(healthy, width, seed=1259)
            test = np.stack([view.transform(im) for im in healthy])
            record["raw_count"] = sum(
                len(mobile.candidates(im, raw)) == raw[4] for im in healthy
            )
            record["corrected_count"] = sum(
                len(mobile.candidates(view.correct(im), view.spec)) == view.spec[4]
                for im in healthy
            )
            record[str(seed)]["test"] = check_counts(test, cal, view.spec[4])
    return record


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    parser.add_argument("--gain", type=float, default=0.0)
    args = parser.parse_args()
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    for root in args.roots:
        print(
            root.name, json.dumps(measure(root, args.gain), allow_nan=False), flush=True
        )

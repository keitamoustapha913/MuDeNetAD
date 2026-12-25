"""Compare inner contact predictions with shuffled and unregularized training."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .area_landmarks import learn_landmarks
from .code_pixels import CodePixels
from .context_absence import response
from .data import load_normals, read
from .inner_contact import InnerContact
from .logical_scan_check import count
from .material_span import MaterialSpan
from .paired_code import PairedCode
from .role_vacancy_check import GROUPS
from .span_break import SpanBreak


def prepare(root, seed, cache=None):
    train, val = [load_normals(root / g / "good") for g in ("train", "validation")]
    if cache is None:
        detector = learn_landmarks(train, seed, refine=True)

        def locate(im):
            return np.column_stack(detector.locate(im))

        rows = {
            "radius": getattr(detector, "radius", 3),
            "train": np.stack([locate(im) for im in train]),
            "val": np.stack([locate(im) for im in val]),
        }
    else:
        rows = cache
    code = PairedCode.learn(train, val, rows, seed)
    pixels = CodePixels.learn(code, train, val, rows, seed)
    colors = response([m["neural"] for m in pixels.neural.values()])
    span = MaterialSpan.learn(code, colors, train, val, rows, seed)
    gap = SpanBreak.learn(span, val, rows, seed)

    def positions(group, index, im):
        return locate(im) if cache is None else rows[group][index]

    return train, val, rows, gap, positions


def run(root, seed, cache=None):
    train, val, rows, gap, positions = prepare(root, seed, cache)
    models = {
        name: InnerContact.learn(gap, train, val, rows, seed, **kw)
        for name, kw in [
            ("contact", {}),
            ("plain", {"regularize": False}),
            ("shuffled", {"shuffle": True}),
        ]
    }
    if models["contact"] is None:
        raise ValueError("Missing normal contacts")
    images = {}
    for group in GROUPS:
        for i, path in enumerate(sorted((root / "test" / group).glob("*.png"))):
            im = read(path)
            row = positions(group, i, im)
            truth = (
                load_mask(root, group, path, im.shape[:2])
                if group != "good"
                else np.zeros(im.shape[:2], bool)
            )
            predictions = {}
            for name, model in models.items():
                if model is None:
                    continue
                scores, masks = model.proposals(im, row)
                if name == "contact":
                    predictions.update({k: count(m, truth) for k, m in masks.items()})
                    if (
                        min(scores) < model.validation["floor"]
                        and "expected_track" in masks
                    ):
                        predictions["floor"] = predictions["expected_track"]
                elif "expected_track" in masks:
                    predictions[name] = count(masks["expected_track"], truth)
            images[group + "/" + path.stem] = [int(truth.sum()), predictions]
    return {
        "models": {
            k: {"validation": m.validation, "extent": m.extent.tolist()} if m else None
            for k, m in models.items()
        },
        "images": images,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("seed", type=int)
    args = parser.parse_args()
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    print(json.dumps(run(args.root, args.seed), allow_nan=False, separators=(",", ":")))

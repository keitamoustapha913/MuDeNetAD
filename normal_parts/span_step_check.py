"""Refit normal landmarks and measure persistent offsets on the linked route."""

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
from .logical_scan_check import count
from .material_span import MaterialSpan
from .paired_code import PairedCode
from .role_vacancy_check import GROUPS
from .span_break import SpanBreak
from .span_step import Step, features


@torch.no_grad()
def probe(model, val, rows):
    traces = torch.tensor(
        np.stack(
            [
                model.trace(model.gap.sample(im, row)[1])
                for im, row in zip(val, rows["val"], strict=True)
            ]
        )
    )
    mid = traces.shape[-1] // 2
    result = {}
    for name, length in [("persistent", mid), ("temporary", 2)]:
        batch = traces.repeat(2, 1, 1)
        batch[:, 1, mid : mid + length] += torch.tensor([0.5, -0.5]).repeat_interleave(
            len(val)
        )[:, None]
        scores = model.net(features(batch, model.signed))[:, 0, mid - 1 : mid + 2]
        result[name] = int((scores.amax(1) > model.limit).sum())
    return dict(result, total=2 * len(val))


def run(root, seed, cache=None):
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
    models = {
        k: Step.learn(gap, val, rows, seed, signed=k == "signed")
        for k in ("signed", "absolute")
    }
    images = {}
    for group in GROUPS:
        for i, path in enumerate(sorted((root / "test" / group).glob("*.png"))):
            im = read(path)
            row = locate(im) if cache is None else rows[group][i]
            truth = (
                load_mask(root, group, path, im.shape[:2])
                if group != "good"
                else np.zeros(im.shape[:2], bool)
            )
            predictions = {}
            for name, model in models.items():
                for held in (False, True):
                    mask = model.predict(im, row, held=held)
                    if mask is not None and mask.any():
                        predictions[name + ("_held" if held else "")] = count(
                            mask, truth
                        )
            images[group + "/" + path.stem] = [int(truth.sum()), predictions]
    return {
        "models": {
            k: {"limit": m.limit, "held": m.held, "probe": probe(m, val, rows)}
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

"""Audit interruption masks against held-out background and material residuals."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import torch

from localization_metrics import load_mask

from .code_pixels import CodePixels
from .context_absence import response
from .data import load_normals, read
from .material_span import MaterialSpan
from .paired_code import PairedCode
from .role_vacancy_check import GROUPS, detect
from .span_backdrop import Backdrop
from .span_break import SpanBreak
from .span_scale import SpanScale


def check(root, seed, rows=None):
    train = load_normals(root / "train/good")
    val = load_normals(root / "validation/good")
    if rows is None:
        rows = detect(train, root, seed)
    code = PairedCode.learn(train, val, rows, seed)
    if len(code.networks) != 2 or len(code.centers) != 2:
        return {}
    pixels = CodePixels.learn(code, train, val, rows, seed)
    colors = response([m["neural"] for m in pixels.neural.values()])
    span = MaterialSpan.learn(code, colors, train, val, rows, seed)
    if span is None:
        return {}
    scale = SpanScale.learn(rows["train"], rows["val"], seed)
    gap = SpanBreak.learn(span, val, rows, seed)
    if gap is None or scale is None:
        return {}
    model = Backdrop.learn(gap, train, rows, seed, val)
    if model is None:
        return {}
    out = {"references": model.references.tolist(), "images": {}}
    for group in GROUPS:
        for path, row in zip(
            sorted((root / "test" / group).glob("*.png")), rows[group], strict=True
        ):
            image = read(path)
            if scale.alarm(row):
                continue
            patch = gap.predict(image, row, scale.threshold)
            if patch is None or not patch.any():
                continue
            frame, mask = gap.sample(image, row)
            scores = model.measure(image, patch, frame)
            support = frame.project(image.shape[:2], mask)
            fraction = float((patch & support).sum() / patch.sum())
            hit = (
                int((patch & load_mask(root, group, path, image.shape[:2])).sum())
                if group != "good"
                else 0
            )
            out["images"][group + "/" + path.stem] = [
                hit,
                int(patch.sum()),
                fraction,
                *scores.tolist(),
            ]
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    args = parser.parse_args()
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    print(
        json.dumps(
            {r.name: {str(s): check(r, s) for s in (42, 7)} for r in args.roots},
            allow_nan=False,
        )
    )

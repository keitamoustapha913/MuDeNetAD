"""Measure local compatibility with unpaired training and unfamiliar views as controls."""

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
from .span_links import SpanLinks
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
    model = SpanLinks.learn(span, train, val, rows, seed)
    if model is None or scale is None:
        return {}
    control = SpanLinks.learn(span, train, val, rows, seed, shuffle=True)

    def stats(pair):
        return [[m.minimum, m.retrieval] for m in (pair.agreement, pair.identity)]

    out = {
        "probe": model.position - 2,
        "paired": stats(model),
        "shuffled": stats(control),
        "images": {},
    }
    for group in GROUPS:
        for path, row in zip(
            sorted((root / "test" / group).glob("*.png")), rows[group], strict=True
        ):
            if scale.alarm(row):
                continue
            image = read(path)
            record = {}
            for name, link, guard in [
                ("paired", model, True),
                ("unfiltered", model, False),
                ("shuffled", control, True),
            ]:
                event = link.inspect(image, row, scale.threshold, guard=guard)
                if event is None:
                    continue
                kind, patch = event
                hit = (
                    int((patch & load_mask(root, group, path, image.shape[:2])).sum())
                    if group != "good"
                    else 0
                )
                record[name] = [kind, hit, int(patch.sum())]
            if record:
                out["images"][group + "/" + path.stem] = record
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

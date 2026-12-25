"""Compare full-frame reporting for global failures against local span masks."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import torch

from .data import load_normals, read
from .role_vacancy_check import GROUPS, detect
from .span_scale import SpanScale


def check(root, seed, span, rows=None):
    if "bounds" not in span:
        return {}
    if rows is None:
        rows = detect(load_normals(root / "train/good"), root, seed)
    model = SpanScale.learn(rows["train"], rows["val"], seed)
    if model is None:
        return {}
    report = {
        "limits": model.limits.tolist(),
        "raw": model.raw.tolist(),
        "threshold": model.threshold,
        "images": {},
    }
    for group in GROUPS:
        for path, row in zip(
            sorted((root / "test" / group).glob("*.png")), rows[group], strict=True
        ):
            alarms = [model.alarm(row, raw=raw) for raw in [False, True]]
            if any(alarms):
                report["images"][group + "/" + path.stem] = [
                    read(path).size // 3,
                    *alarms,
                ]
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("span", type=Path)
    parser.add_argument("roots", nargs="+", type=Path)
    args = parser.parse_args()
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    spans = json.loads(args.span.read_text())
    print(
        json.dumps(
            {
                r.name: {str(s): check(r, s, spans[r.name][str(s)]) for s in (42, 7)}
                for r in args.roots
            },
            allow_nan=False,
        )
    )

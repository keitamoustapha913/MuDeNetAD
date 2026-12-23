"""Evaluate bottle component predictions, using masks only after inference."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np

from bottle_parts import BottleParts, read
from localization_metrics import (
    BIN,
    THRESHOLD,
    histograms,
    load_mask,
    metrics,
    summarize,
)

__all__ = ["BIN", "THRESHOLD", "histograms", "load_mask", "metrics", "run", "summarize"]


def run(root, split, relations, output, maps=None, closed_set=False, surface=True):
    cv.setNumThreads(1)
    training = sorted((root / "train/good").glob("*.png"))
    model = BottleParts([read(f) for f in training])
    groups = {}
    detail = {}
    for group in ("good", "logical_anomalies", "structural_anomalies"):
        rows = []
        for i, path in enumerate(sorted((root / "test" / group).glob("*.png"))):
            if split != "all" and (i % 4 == 0) != (split == "dev"):
                continue
            score, (events, *_) = model.predict(
                read(path), relations, closed_set, surface=surface
            )
            score = np.rint(score * 255).astype("uint8")
            if maps:
                (maps / group).mkdir(parents=True, exist_ok=True)
                if not cv.imwrite(str(maps / group / path.name), score):
                    raise OSError("Unable to write score map")
            mask = (
                np.zeros_like(score, dtype=bool)
                if group == "good"
                else load_mask(root, group, path, score.shape)
            )
            hist = histograms(score, mask)
            rows.append(hist)
            detail[f"{group}/{path.stem}"] = dict(
                events=events,
                foreground=int(hist[0].sum()),
                predicted=int(hist[:2, BIN:].sum()),
                hits=int(hist[0, BIN:].sum()),
                **(metrics(hist) if mask.any() else {}),
            )
        groups[group] = np.stack(rows)
    report = summarize(groups)
    check = (
        summarize({k: v[np.arange(len(v)) % 4 != 0] for k, v in groups.items()})
        if split == "all"
        else None
    )
    print(json.dumps(report, indent=2))
    if output:
        output.write_text(
            json.dumps(
                {
                    "train_images": len(training),
                    "split": split,
                    "relations": relations,
                    "closed_set": closed_set,
                    "surface": surface,
                    "results": report,
                    "check": check,
                    "per_image": detail,
                },
                indent=2,
            )
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--split", choices=["dev", "check", "all"], default="dev")
    parser.add_argument("--no-relations", action="store_true")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--maps", type=Path)
    parser.add_argument("--closed-set", action="store_true")
    parser.add_argument(
        "--no-surface",
        action="store_true",
        help="Reproduce the original fixed-region detector",
    )
    args = parser.parse_args()
    run(
        args.root,
        args.split,
        not args.no_relations,
        args.output,
        args.maps,
        args.closed_set,
        not args.no_surface,
    )

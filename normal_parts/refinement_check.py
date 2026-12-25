"""Compare mask refinement controls on fixed upstream predictions."""

import argparse
import copy
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import BIN, load_mask

from .data import load_normals, read
from .report import summarize_run
from .zone_refinement import ZoneRefinement


def compare(model, image, mask):
    """Use identical incoming masks and modify only the refinement decision."""
    full = model
    model = copy.copy(model)
    model.mark = None
    unrestricted = copy.copy(model)
    unrestricted.minimum = 0
    refined = model.refine(image, mask)
    trimmed = full.refine(image, mask)
    return {
        "original": mask,
        "dilation": cv.dilate(mask.astype("uint8"), np.ones((3, 3), "uint8")) > 0,
        "unrestricted": unrestricted.refine(image, mask),
        "refined": refined,
        "trim_only": trimmed,
        "new_marks_only": refined,
        "both": trimmed,
    }


def summarize(rows):
    hits, predicted, foreground, changed = map(sum, zip(*rows))
    per_image = [2 * h / (p + f) for h, p, f, _ in rows if f]
    return {
        "hits": hits,
        "predicted": predicted,
        "foreground": foreground,
        "changed": changed,
        "dice": 2 * hits / (predicted + foreground),
        "macro_anomaly_dice": sum(per_image) / len(per_image),
    }


def probe(root, output):
    prior = summarize_run(root, output)
    run = json.loads((output / "report.json").read_text())
    if run.get("inventory_method") != "support":
        raise ValueError("Expected complete repeated-zone predictions")
    train = load_normals(root / "train/good")
    model = ZoneRefinement.learn(
        train, run["regions"], run["seed"], load_normals(root / "validation/good")
    )
    if model is None:
        raise ValueError("Insufficient normal component support")
    records = {
        name: []
        for name in (
            "original",
            "dilation",
            "unrestricted",
            "refined",
            "trim_only",
            "new_marks_only",
            "both",
        )
    }
    for key, row in run["per_image"].items():
        group = key.split("/")[0]
        if group == "logical_anomalies":
            continue
        name = key + ".png"
        mask = cv.imread(str(output / "maps" / name), cv.IMREAD_GRAYSCALE) >= BIN
        if row["events"] in (["zone_damage"], ["zone_detail"]):
            proposals = compare(model, read(root / "test" / name), mask)
        else:
            proposals = dict.fromkeys(records, mask)
            if not row["events"]:
                mark = model.mark.predict(read(root / "test" / name))
                if mark is not None:
                    proposals["new_marks_only"] = proposals["both"] = mark
        truth = (
            np.zeros_like(mask)
            if group == "good"
            else load_mask(root, group, Path(name), mask.shape)
        )
        for tag, pred in proposals.items():
            records[tag].append(
                (
                    int((pred & truth).sum()),
                    int(pred.sum()),
                    int(truth.sum()),
                    int(np.any(mask != pred)),
                )
            )
    result = {name: summarize(rows) for name, rows in records.items()}
    if (
        abs(
            result["original"]["dice"]
            - prior["results"]["structural_anomalies"]["dice"]
        )
        > 1e-10
    ):
        raise ValueError("Inconsistent original overlap")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    cv.setNumThreads(1)
    torch.set_num_threads(2)
    print(json.dumps(probe(args.root, args.output), indent=2, allow_nan=False))

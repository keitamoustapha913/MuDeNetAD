"""Compare mask extent while holding surface alarms fixed."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .area_landmarks import learn_landmarks
from .data import load_normals, read
from .evidence_context_results import verify
from .logical_scan_results import summarize
from .relief_extent import fit, footprint, masks, proposals
from .surface_relief import SurfaceRelief, crops, dent, response


def synthetic_check(fitted, model, val, seed, *, visible=False):
    rng = np.random.default_rng(seed + 1)
    scores = {}
    total = 0
    for image in val:
        views = crops(image, fitted.detector.locate(image)[0][:-1], fitted.radius)
        changed, labels = zip(*(dent(view, rng) for view in views), strict=True)
        for original, view, label, field in zip(
            views,
            changed,
            labels,
            response(fitted.model, np.stack(changed)),
            strict=True,
        ):
            total += 1
            if visible:
                label = footprint(original, view, label)
            truth = cv.resize(label, (64, 64), interpolation=cv.INTER_AREA) > 0.5
            for name, mask in (
                proposals(model, view, field, fitted.limits[0, 0]) or {}
            ).items():
                scores.setdefault(name, []).append(
                    float(2 * (truth & mask).sum() / (truth.sum() + mask.sum()))
                )
    return {
        "total": total,
        "detected": len(scores.get("base", [])),
        "mean": {k: float(np.mean(v)) for k, v in scores.items()},
    }


def evaluate_fit(root, seed, train, val, fitted):
    rows = verify(
        json.loads(Path("normal_parts_evidence_context_results.json").read_text()),
        Path("."),
    )[root.name][str(seed)]
    previous = json.loads(Path("normal_parts_region_lines_results.json").read_text())[
        str(seed)
    ]
    rows.update(previous["changes"]["color"])
    ref = json.loads(Path("normal_parts_surface_relief_results.json").read_text())[
        str(seed)
    ]
    model, n = fit(fitted, train, seed)
    outer, count = fit(fitted, train, seed, visible=True)
    if n != count:
        raise ValueError("Different training crops")
    changes = {}
    for key, (t, _, p) in rows.items():
        if p:
            continue
        path = root / "test" / (key + ".png")
        im = read(path)
        proposals = masks(fitted, model, im)
        if proposals:
            expanded = masks(fitted, outer, im)
            for mode in ("max", "q97"):
                if mode + "_base" in proposals:
                    proposals[mode + "_visible"] = expanded[mode + "_learned"]
        if not proposals:
            continue
        truth = (
            load_mask(root, path.parent.name, path, im.shape[:2])
            if path.parent.name != "good"
            else np.zeros(im.shape[:2], bool)
        )
        if truth.sum() != t:
            raise ValueError(key)
        for name, m in proposals.items():
            changes.setdefault(name, {})[key] = [
                t,
                int((truth & m).sum()),
                int(m.sum()),
            ]
    for mode, base in [("max", "single"), ("q97", "single97")]:
        if changes[mode + "_base"] != ref["changes"][base]:
            raise ValueError("Different starting predictions")
    simulated = synthetic_check(fitted, model, val, seed)
    full = synthetic_check(fitted, model, val, seed, visible=True)
    for result, visible in [(simulated, False), (full, True)]:
        other = synthetic_check(fitted, outer, val, seed, visible=visible)
        result["mean"]["visible"] = other["mean"]["learned"]
    return {
        "samples": n,
        "synthetic": simulated,
        "footprint": full,
        "changes": changes,
        "reports": {k: summarize(rows | v) for k, v in changes.items()},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("seed", type=int)
    args = parser.parse_args()
    torch.set_num_threads(1)
    cv.setNumThreads(1)
    train = load_normals(args.root / "train/good")
    val = load_normals(args.root / "validation/good")
    detector = learn_landmarks(train, args.seed, refine=True)
    fitted = SurfaceRelief.learn(detector, train, val, args.seed)
    print(
        json.dumps(
            evaluate_fit(args.root, args.seed, train, val, fitted),
            separators=(",", ":"),
            allow_nan=False,
        )
    )

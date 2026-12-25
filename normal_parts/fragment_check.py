"""Measure fragment recognition and localization on edits of normal validation components."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from .data import load_normals
from .zone_completion import complete
from .zone_contrast import ZoneContrast
from .zone_fragment import fit, reconstruct, samples, score, truncate


def dice(mask, target):
    return 2 * int((mask & target).sum()) / max(1, int(mask.sum() + target.sum()))


def probe(contrast, net, validation, seed):
    """Test both ends of the same intact components before scene-level calibration."""
    rows = samples(contrast, validation)
    if not rows:
        raise ValueError("No complete validation components")
    rng = np.random.default_rng(seed)
    result = {
        "components": len(rows),
        "intact_alarms": sum(int(score(net, item[0])[0] > 0) for item in rows),
    }
    for side, key in ((1, "long_end"), (-1, "short_end")):
        scores = []
        for item in rows:
            edited = truncate(item, rng, side)
            target = item[0].any(2) & ~edited.any(2)
            conf, prior = score(net, edited)
            original = complete(edited, contrast.bank, cutoff=0.28)
            unconditioned, _ = reconstruct(contrast.template, edited, 0)
            aligned, _ = reconstruct(contrast.template, edited, prior * 0.5)
            predicted = aligned[32:144, 32:144] > 0.22

            scores.append(
                (
                    conf > 0,
                    side * prior > 0,
                    dice(original, target),
                    dice(unconditioned[32:144, 32:144] > 0.22, target),
                    dice(predicted, target),
                    dice(predicted, target) if conf > 0 else 0,
                )
            )
        alarm, correct, baseline, unguided, aligned, detected = np.mean(scores, axis=0)
        result[key] = {
            "alarm_rate": float(alarm),
            "side_accuracy": float(correct),
            "template_mean_dice": float(baseline),
            "unguided_mean_dice": float(unguided),
            "reconstruction_mean_dice": float(aligned),
            "with_classification_mean_dice": float(detected),
        }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("report", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    cv.setNumThreads(1)
    report = json.loads(args.report.read_text())
    if report.get("inventory_method") != "support":
        parser.error("Expected a shared model with repeated zones")
    train = load_normals(args.root / "train/good")
    validation = load_normals(args.root / "validation/good")
    contrast = ZoneContrast.learn(train, report["regions"])
    if contrast is None:
        parser.error("No stable contrast")
    seed = report["seed"]
    net = fit(contrast, train, seed)
    if net is None:
        parser.error("Insufficient intact components")
    print(json.dumps(probe(contrast, net, validation, seed), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()

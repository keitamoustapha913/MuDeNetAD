"""Measure the effect of mirrored views on edits of isolated normal validation crops."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from .data import load_normals
from .zone_silhouette import ZoneSilhouette, consensus, deform, gap_energy, silhouette
from .zone_surface import views


def isolated(masks):
    """Select fully visible examples without requiring names or damage annotations."""
    rows = []
    for mask in masks:
        count, labels, stats, centers = cv.connectedComponentsWithStats(
            mask[:, :, 0].copy()
        )
        if count < 2:
            continue
        j = 1 + stats[1:, 4].argmax()
        x, y, w, h, area = stats[j]
        if min(x, y, mask.shape[1] - x - w, mask.shape[0] - y - h) > 1:
            rows.append((mask, labels == j, centers[j], area))
    if not rows:
        return []
    typical = np.median([row[-1] for row in rows])
    return [row[:-1] for row in rows if 0.7 * typical < row[-1] < 1.35 * typical]


@torch.no_grad()
def probe(detector, validation):
    masks = [
        silhouette(views(im, detector.regions), detector.background)
        for im in validation
    ]
    single = max(
        gap_energy(value, view)
        for batch in masks
        for value, view in zip(
            detector.model(torch.from_numpy(batch)).numpy(), batch, strict=True
        )
    )
    limits = [single, detector.limit]
    rows = isolated(np.concatenate(masks))
    if not rows:
        raise ValueError("No isolated normal validation components")
    rng = np.random.default_rng(42)
    result = {
        "crops": len(rows),
        "limits": dict(zip(["single", "mirrored"], limits, strict=True)),
    }
    for name, mode in [("clean", 0), ("long_end", 2), ("opposite_end", 4), ("bend", 6)]:
        results = [[], []]
        for j in range(0, len(rows), 16):
            samples = [deform(row, mode, rng) for row in rows[j : j + 16]]
            x, y = map(np.stack, zip(*samples, strict=True))
            for k, logits in enumerate(
                (
                    detector.model(torch.from_numpy(x)).numpy(),
                    consensus(detector.model, x),
                )
            ):
                for image, gt, val in zip(x, y, logits, strict=True):
                    active = gap_energy(val, image) > limits[k]
                    mask = (cv.resize(val, (112, 112)) > 1.5) & active
                    target = gt > 0.5
                    hits = int((mask & target).sum())
                    results[k].append(
                        (
                            bool(mask.any()),
                            hits > 0,
                            2 * hits / max(1, int(mask.sum() + target.sum())),
                        )
                    )
        result[name] = {}
        for key, stats in zip(["single", "mirrored"], results, strict=True):
            alarms, hits, dice = zip(*stats, strict=True)
            result[name][key] = {
                "alarms": sum(alarms),
                "overlap": sum(hits),
                "mean_dice": float(np.mean(dice)) if mode else None,
            }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument(
        "report",
        type=Path,
        help="Report from the shared model supplying the learned regions and seed",
    )
    args = parser.parse_args()
    torch.set_num_threads(2)
    cv.setNumThreads(1)
    report = json.loads(args.report.read_text())
    if report.get("inventory_method") != "support":
        parser.error("Expected a shared model with repeated zones")
    train = load_normals(args.root / "train/good")
    validation = load_normals(args.root / "validation/good")
    detector = ZoneSilhouette.learn(
        train, validation, report["regions"], report["seed"]
    )
    if detector is None:
        parser.error("No stable normal silhouettes")
    print(json.dumps(probe(detector, validation), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()

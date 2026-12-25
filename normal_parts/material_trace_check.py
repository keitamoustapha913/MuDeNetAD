"""Audit directional anomalies and artificial marks on held-out clean images."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .data import load_normals, read
from .material_trace import MaterialTrace, Scan
from .mixture_check import discover


def insert(gray, scan, angle, opacity):
    """Place an oblique dark mark at the deepest interior point."""
    x, y, _, _ = scan.window
    padded = np.pad(np.uint8(scan.mask), 1)
    center = np.array(cv.minMaxLoc(cv.distanceTransform(padded, cv.DIST_L2, 5))[3]) - 1
    c, s = np.cos(angle), np.sin(angle)
    v, u = np.ogrid[: gray.shape[0], : gray.shape[1]]
    v, u = v - y - center[1], u - x - center[0]
    mask = (np.abs(v * c - u * s) < scan.offset / 2) & (
        np.abs(v * s + u * c) < scan.length * 0.65
    )
    changed = gray.copy()
    low = np.percentile(gray[mask], 5)
    changed[mask] = np.rint((1 - opacity) * gray[mask] + opacity * low)
    return changed, mask


def summary(mask, truth):
    return [int((mask & truth).sum()), int(mask.sum()), int(truth.sum())]


def run(root, seed):
    train = load_normals(root / "train/good")
    val = load_normals(root / "validation/good")
    results = []
    for region in discover(train, val, seed):
        scan = Scan.from_region(region, train[0].shape[:2])
        if scan is None:
            continue

        def collect(images, scan=scan):
            return np.concatenate(
                [scan.candidates(cv.cvtColor(im, cv.COLOR_BGR2GRAY)) for im in images]
            )

        rows, held = collect(train), collect(val)
        model = MaterialTrace.from_rows(scan, rows, held, seed)
        if model is None:
            continue
        clean = np.vstack([rows, held])
        limits = {
            "contrast": float(clean[:, 4].max()),
            "ratio": float(clean[:, 3].max()),
            "neural": model.limit,
        }

        def predict(gray, scan=scan, model=model, limits=limits):
            candidates = scan.candidates(gray)
            metrics = {
                "contrast": candidates[:, 4],
                "ratio": candidates[:, 3],
                "neural": model.scores(candidates),
            }
            for name, score in metrics.items():
                mask = np.zeros_like(gray, bool)
                if len(score) and score.max() > limits[name]:
                    mask = scan.trace(gray, candidates[score.argmax()])
                yield name, mask

        test = {k: {} for k in limits}
        simulations = {}
        rng = np.random.default_rng(seed)
        for group in ("good", "logical_anomalies", "structural_anomalies"):
            for path in sorted((root / "test" / group).glob("*.png")):
                gray = cv.cvtColor(read(path), cv.COLOR_BGR2GRAY)
                for name, mask in predict(gray):
                    if mask.any():
                        truth = (
                            load_mask(root, group, path, gray.shape)
                            if group != "good"
                            else np.zeros_like(gray, bool)
                        )
                        test[name][f"{group}/{path.stem}"] = summary(mask, truth)
                if group == "good":
                    angle = rng.uniform(0, np.pi)
                    for opacity in (0.75, 1.0):
                        changed, truth = insert(gray, scan, angle, opacity)
                        simulations.setdefault(str(opacity), {})[path.stem] = {
                            name: summary(mask, truth)
                            for name, mask in predict(changed)
                        }
        results.append(
            {
                "model": model.report(),
                "limits": limits,
                "test": test,
                "synthetic": simulations,
            }
        )
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    cv.setNumThreads(1)
    torch.set_num_threads(2)
    print(json.dumps(run(args.root, args.seed), allow_nan=False))

"""Measure gain recovery and isolated inventory masks under test-time lighting shifts."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .data import load_normals, read
from .live_evaluate import TARGETS, score
from .live_inventory import fit_mobile
from .logical_scan_check import count
from .scene_lighting import Lighting, perturb


def measure(train, valid, test, seed, predict=None, gain_seed=1259):
    rng = np.random.default_rng(gain_seed)
    adaptive, (learned, uniform), selected = Lighting.select(train, valid, seed)
    records = {k: {} for k in ("original", "shifted", "uniform", "learned", "adaptive")}
    errors = []
    changed = []
    adapted = []
    for key, im, truth in test:
        a = rng.uniform(0.7, 1.3)
        edited = perturb(im, a)
        if learned.correction(im) != 1:
            changed.append(key)
        if adaptive.correction(im) != 1:
            adapted.append(key)
        errors.append(
            [
                abs(a - y)
                for y in (
                    1,
                    uniform.gain(edited),
                    learned.gain(edited),
                    uniform.correction(edited),
                    learned.correction(edited),
                    adaptive.correction(edited),
                )
            ]
        )
        if predict is not None:
            for name, img in zip(
                records,
                (im, edited, uniform(edited), learned(edited), adaptive(edited)),
                strict=True,
            ):
                records[name][key] = count(predict(img), truth)
    result = {
        "photos": len(errors),
        "changes": changed,
        "adaptive_changes": adapted,
        "uniform_selected": bool(selected),
        "adaptive_limit": adaptive.limit,
        "limit": learned.limit,
        "errors": np.mean(errors, 0).tolist(),
    }
    if predict is not None:
        for name, rows in records.items():
            result[name] = {
                "different": sum(v != records["original"][k] for k, v in rows.items())
            }
            for group in TARGETS:
                stats = score(rows, group)
                result[name][group] = [
                    stats[k] for k in ("pooled", "mean", "overlap", "healthy_alarms")
                ]
    return result


def photos(root, annotations):
    for p in sorted(root.glob("test/*/*.png")):
        im = read(p)
        group = p.parent.name
        truth = (
            load_mask(root, group, p, im.shape[:2])
            if annotations and group != "good"
            else np.zeros(im.shape[:2], bool)
        )
        yield group + "/" + p.stem, im, truth


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--inventory", action="store_true")
    mode.add_argument("--full", action="store_true")
    parser.add_argument("--seed", type=int, choices=[42, 7])
    parser.add_argument("--gain-seed", type=int, default=1259)
    args = parser.parse_args()
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    for seed in [args.seed] if args.seed is not None else [42, 7]:
        if args.full:
            from .live_scene import fit_scenes

            scenes = fit_scenes(args.roots, seed, lighting=False)
        for index, root in enumerate(args.roots):
            train, valid = [
                load_normals(root / g / "good") for g in ("train", "validation")
            ]
            predict = None
            if args.full:
                predict = scenes[index].predict
            elif args.inventory:
                predict = fit_mobile(train, valid, seed)
            result = measure(
                train,
                valid,
                photos(root, predict is not None),
                seed,
                predict,
                args.gain_seed,
            )
            print(root.name, seed, json.dumps(result, allow_nan=False), flush=True)

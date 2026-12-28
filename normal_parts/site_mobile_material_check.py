"""Audit learned mobile inventory without using gradient center labels."""

import argparse
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .data import load_normals, read
from .site_inventory import Inventory
from .site_mass_geometry_check import summarize
from .site_mobile_material import MobileInventory, MobileMaterial


def check(
    root,
    spans=False,
    turns=False,
    shared=False,
    recount=False,
    space=False,
    presence=False,
    nested=False,
    patterns=False,
    link=False,
    motion=False,
):
    nested = nested or patterns
    shared = shared or nested or link or motion
    space = space or presence
    recount = recount or space
    turns = turns or recount
    spans = spans or turns
    train = load_normals(root / "train/good")
    validation = load_normals(root / "validation/good")
    for seed in (42, 7):
        if shared:
            model = Inventory.learn(
                train,
                validation,
                seed,
                nested=nested,
                patterns=patterns,
                presence=presence,
                link=link,
                motion=motion,
            )
            report = type(model.model).__name__ if model else "abstain"
        else:
            model, report = (MobileInventory if spans else MobileMaterial).learn(
                train, validation, seed, control=True
            )
        print(root.name, seed, report, flush=True)
        if model is None:
            continue
        mobile = model.model if shared else model
        if recount and isinstance(mobile, MobileInventory) and mobile.span is not None:
            if not (shared and presence):
                mobile.fit_checks(
                    train, validation, seed, space=space, presence=presence
                )
            print("surplus threshold", mobile.counter.threshold, flush=True)
            if presence:
                print("absence limit", mobile.presence.absent, flush=True)
        records = {}
        for path in sorted(root.glob("test/*/*.png")):
            image = read(path)
            group = path.parent.name
            masks = (
                model.options(image, turns=True)
                if turns and not shared
                else model.options(image)
            )
            truth = (
                load_mask(root, group, path, image.shape[:2])
                if group != "good"
                else np.zeros(image.shape[:2], bool)
            )
            for label, mask in masks.items():
                records.setdefault(label, []).append(
                    (
                        group == "good",
                        group == "logical_anomalies",
                        mask.sum(),
                        truth.sum(),
                        (mask & truth).sum(),
                    )
                )
        for label, rows in records.items():
            print(root.name, seed, label, summarize(rows), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    parser.add_argument("--spans", action="store_true")
    parser.add_argument(
        "--turns",
        action="store_true",
        help="compare rotated length predictions (implies --spans)",
    )
    parser.add_argument(
        "--shared",
        action="store_true",
        help="discover fixed or mobile inventory, including rotated lengths",
    )
    parser.add_argument(
        "--recount",
        action="store_true",
        help="learn aligned candidate validity (implies --turns)",
    )
    parser.add_argument(
        "--space",
        action="store_true",
        help="predict available area for missing parts (implies --recount)",
    )
    parser.add_argument(
        "--presence",
        action="store_true",
        help="compare missing and wrong-length explanations (implies --space)",
    )
    parser.add_argument(
        "--nested",
        action="store_true",
        help="discover inventories inside recurring materials (implies --shared)",
    )
    parser.add_argument(
        "--patterns",
        action="store_true",
        help="check the amount and peak of recurring appearances (implies --nested)",
    )
    parser.add_argument(
        "--link",
        action="store_true",
        help="try learned border contrast and paired supports after materials decline (implies --shared)",
    )
    parser.add_argument(
        "--motion",
        action="store_true",
        help="try learned motion groups after paired supports decline (implies --link)",
    )
    args = parser.parse_args()
    for root in args.roots:
        check(
            root,
            args.spans,
            args.turns,
            args.shared,
            args.recount,
            args.space,
            args.presence,
            args.nested,
            args.patterns,
            args.link,
            args.motion,
        )

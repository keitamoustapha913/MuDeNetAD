"""Audit agreement of learned materials and localization on unseen photos."""

import argparse
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .data import read
from .site_mass_geometry_check import summarize
from .site_material_codes import (
    encode,
    fields,
    fit,
    interiors,
    outline,
    patches,
    regions,
)


def check(root, shuffle=False, compact=False):
    def features(group, step):
        paths = sorted((root / group).glob("*.png"))
        return np.stack([patches(read(p)) for p in paths[::step]])

    train = features("train/good", 6)
    val = features("validation/good", 1)
    for seed in (42, 7):
        model = fit(train, seed, shuffle=shuffle)
        reference = encode(model, train).mean(0)
        parts = interiors(reference) if compact else regions(reference)
        predictions = encode(model, val)
        agreement = np.mean(predictions.argmax(3) == reference.argmax(2))
        print(
            root.name,
            seed,
            "agreement",
            round(float(agreement), 4),
            "regions",
            [(int(mask.sum()), int(code)) for mask, code in parts],
            flush=True,
        )
        if len(parts) < 2:
            continue
        limits = np.max([fields(p, parts) for p in predictions], axis=0)
        records = {"whole": [], "local": []}
        for path in sorted(root.glob("test/*/*.png")):
            group = path.parent.name
            image = read(path)
            pred = encode(model, patches(image)[None])[0]
            masks = outline(pred, parts, limits)
            truth = (
                load_mask(root, group, path, image.shape[:2])
                if group != "good"
                else np.zeros(image.shape[:2], bool)
            )
            for key, mask in zip(records, masks, strict=True):
                m = (
                    cv.resize(
                        mask.astype("B"),
                        image.shape[1::-1],
                        interpolation=cv.INTER_NEAREST,
                    )
                    > 0
                )
                records[key].append(
                    (
                        group == "good",
                        group == "logical_anomalies",
                        m.sum(),
                        truth.sum(),
                        (m & truth).sum(),
                    )
                )
        for key, rows in records.items():
            print(root.name, seed, key, summarize(rows), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    parser.add_argument("--shuffle", action="store_true")
    parser.add_argument("--interiors", action="store_true")
    args = parser.parse_args()
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    for root in args.roots:
        check(root, args.shuffle, args.interiors)

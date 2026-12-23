"""Paired stratified image bootstrap for the component detector ablations."""

import argparse
import json
from pathlib import Path

import numpy as np


def bootstrap(full, ablated, repeats=10000, *, surface=False, all_images=False):
    options = ("surface", "relations", "closed_set")
    if "regions" in full:
        if surface:
            raise ValueError("Surface ablation applies only to the fixed-region baseline")
        options = ("seed", "regions", "validation_images", "modes", "relations")
    for option in options:
        changed = option == ("surface" if surface else "relations")
        if changed:
            if not full[option] or ablated[option]:
                raise ValueError(f"Expected {option} enabled first and disabled second")
        elif full[option] != ablated[option]:
            raise ValueError(f"Unmatched {option} settings")
    if full["split"] != "all" or ablated["split"] != "all":
        raise ValueError("Both runs must use --split all")
    a, b = full["per_image"], ablated["per_image"]
    if a.keys() != b.keys() or full["train_images"] != ablated["train_images"]:
        raise ValueError("Unmatched data")
    rng = np.random.default_rng(42)
    totals = np.zeros((repeats, 2, 2))
    for group in ("good", "structural_anomalies" if surface else "logical_anomalies"):
        names = sorted(n for n in a if n.startswith(group + "/"))
        check = [n for i, n in enumerate(names) if all_images or i % 4 != 0]
        if any(a[n]["foreground"] != b[n]["foreground"] for n in check):
            raise ValueError("Ground truths differ")
        counts = np.array(
            [
                [
                    [2 * r[n]["hits"], r[n]["foreground"] + r[n]["predicted"]]
                    for r in (a, b)
                ]
                for n in check
            ]
        )
        draws = rng.integers(len(check), size=(repeats, len(check)))
        totals += counts[draws].sum(axis=1)
    dice = totals[:, :, 0] / totals[:, :, 1]
    return np.percentile(dice[:, 0] - dice[:, 1], [2.5, 97.5])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("full", type=Path)
    parser.add_argument("ablated", type=Path)
    parser.add_argument("--surface", action="store_true")
    parser.add_argument("--all-images", action="store_true")
    args = parser.parse_args()
    print(
        bootstrap(
            json.loads(args.full.read_text()),
            json.loads(args.ablated.read_text()),
            surface=args.surface,
            all_images=args.all_images,
        )
    )

"""Rescore overlapping pixels on fresh fits and the previous circle baseline."""

import json
import sys
from pathlib import Path

import numpy as np

from localization_metrics import load_mask
from normal_parts.data import read
from normal_parts.warning_cache import score
from spill_object_report import metrics, starting
from spill_object_vote import agreed
from surface_transfer_masks import decode


def inspect(root, group, table):
    keys = set()
    circle = {}
    controls = {}
    areas = []
    for product, seed, (size, r, limit, limits, rows, old) in group:
        if (
            product != root.name
            or size != len(table)
            or not (rows.keys() | old.keys()) <= table.keys()
        ):
            raise ValueError("Unknown photos")
        if seed in (42, 7, 13, 29):
            control = json.loads(Path(f"spill_object_wide_{seed}.txt").read_text())
            if (
                control[:2] != [product, seed]
                or control[2][:-1] != [size, r, limit, limits]
                or control[2][-1].keys() != rows.keys()
            ):
                raise ValueError("Inconsistent proposals")
            controls[seed] = control[2][-1]
        areas.append(limits)
        if old:
            if seed != 42:
                raise ValueError("Unexpected control")
            circle = old
        keys.update(rows)
        keys.update(old)
    changes = {}
    comparison = {}
    for key in sorted(keys):
        path = root / "test" / (key + ".png")
        shape = read(path).shape[:2]
        prior = table[key]
        masks = [
            decode(data[-2][key], shape) if key in data[-2] else None
            for _, _, data in group
        ]
        proposed = agreed(masks, areas, prior[2])
        truth = (
            load_mask(root, path.parent.name, path, shape)
            if path.parent.name != "good"
            else np.zeros(shape, bool)
        )
        if truth.sum() != prior[0]:
            raise ValueError("Annotations changed")
        for (_, seed, _), mask in zip(group, masks, strict=True):
            if (
                seed in controls
                and mask is not None
                and score(mask, truth) != controls[seed][key]
            ):
                raise ValueError("Refitted counts changed")
        if proposed is not None:
            changes[key] = score(proposed, truth)
        if key in circle and prior[2]:
            comparison[key] = score(decode(circle[key], shape), truth)
    return changes, comparison


def audit(root):
    tables = starting()
    table = tables[root.name]
    first = []
    fresh = []
    for seed, other in ((42, 11), (7, 23), (13, 37), (29, 53)):
        a, b = map(
            json.loads, Path(f"spill_object_masks_{other}.txt").read_text().splitlines()
        )
        if a[1] != other or b[1] != seed:
            raise ValueError("Seed mismatch")
        fresh.append(a)
        first.append(b)
    initial, old = inspect(root, first, table)
    repeat, _ = inspect(root, fresh, table)
    for name, changes in [
        ("prior", {}),
        ("initial", initial),
        ("fresh", repeat),
        ("circle", old),
    ]:
        yield [
            name,
            changes,
            *metrics(tables | {root.name: table | changes}, root.name),
        ]


if __name__ == "__main__":
    for row in audit(Path(sys.argv[1])):
        print(json.dumps(row, allow_nan=False))

"""Recount changed pixels while checking every original region alarm."""

import argparse
import json
from pathlib import Path

import numpy as np

from . import region_depth_results as depth
from .material_regions_results import summarize_rows
from .multi_vacancy_results import annotations
from .pose_shortfall import SEEDS


def simulation(rows):
    x = np.asarray(rows)
    if x.ndim != 3 or x.shape[1:] != (2, 3) or not len(x):
        raise ValueError("Missing simulation pairs")
    n, h, a = x.transpose(2, 0, 1)
    if (
        not ((n > 0) & (a > 0) & (h >= 0) & (h <= np.minimum(n, a))).all()
        or (n[:, 0] != n[:, 1]).any()
        or (a[:, 0] != a[:, 1]).any()
    ):
        raise ValueError("Invalid simulation pairs")
    return len(x), (200 * h / (n + a)).mean(0).tolist()


def paired_interval(rows):
    """Resample validation photographs, keeping four related edits together."""
    simulation(rows)
    n, h, a = np.asarray(rows).transpose(2, 0, 1)
    if len(n) % 4:
        raise ValueError("Incomplete photo groups")
    changes = np.diff(200 * h / (n + a), axis=1).reshape(-1, 4).mean(1)
    rng = np.random.default_rng(42)
    means = rng.choice(changes, size=(5000, len(changes))).mean(1)
    return np.percentile(means, [2.5, 97.5]).tolist()


def compare(base, record, test, seed):
    if (record is None) != (test is None) or (
        record is not None and record["test"].keys() != test.keys()
    ):
        raise ValueError("Changed region alarms")
    out = {}
    for key, (total, opts) in base.items():
        row = [opts[-1]] * 4
        if test is not None and key in test:
            pairs = record["test"][key][1]
            for s, areas, updated in zip(SEEDS, pairs, test[key], strict=True):
                old = areas[-1]
                if old is None:
                    if updated is not None:
                        raise ValueError("Added alarm")
                    continue
                if updated is None or len(updated) != 4 or updated[0] != old:
                    raise ValueError("Changed original pixels")
                for n, h, a in updated:
                    if n != total or a != old[2] or not 0 <= h <= min(n, a):
                        raise ValueError("Changed area or invalid overlap")
                if s == seed and not opts[0][1]:
                    row = [m[1:] for m in updated]
        out[key] = (total, row)
    return out


def product_rows(truth, records, seed):
    archives = [
        json.loads(Path(f"normal_parts_pose_{name}_results.json").read_text())
        for name in ("pair", "trace", "period")
    ]
    original = json.loads(Path("normal_parts_interior_flow_results.json").read_text())
    regions = json.loads(Path("normal_parts_region_depth_results.json").read_text())
    base = depth.previous.trace.previous.baseline(truth, seed)
    if any(d.keys() != base.keys() for d in [records, regions, original, *archives]):
        raise ValueError("Product set changed")
    rows = []
    for p, items in base.items():
        before = depth.previous.compare(items, *(d[p] for d in archives), seed)
        prior = depth.compare(before, original[p], regions[p], seed)
        rows.append((p, compare(prior, regions[p], records[p]["test"], seed)))
    return rows


def report(truth, records, seed):
    return summarize_rows(
        product_rows(truth, records, seed), ("pooled_training", "transfer", "blurred")
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    truth = annotations(parser.parse_args().roots)
    records = json.loads(Path("normal_parts_rough_refinement_results.json").read_text())
    for name, row in records.items():
        for key in ("simulated", "held_out"):
            if key in row:
                print(
                    json.dumps(
                        [name, key, simulation(row[key]), paired_interval(row[key])]
                    )
                )
    for seed in SEEDS:
        print(json.dumps([seed, report(truth, records, seed)]))

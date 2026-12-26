"""Audit fragment detections, normal calibration and integrated mask counts."""

import argparse
import itertools
import json
from pathlib import Path

import numpy as np

from .color_distance_results import verify_live
from .logical_scan_results import summarize
from .patch_balance_results import read
from .region_repair_results import inspect
from .spatial_intrusion_results import run as previous


def compare(prior, stage):
    inspect(prior, stage)
    limits = stage["limits"]
    if set(limits) != {"train", "val"}:
        raise ValueError("Missing normal split")
    for pair in limits.values():
        if (
            len(pair) != 2
            or not np.isfinite(pair).all()
            or pair[0] < 0
            or not 0 <= pair[1] <= 1
        ):
            raise ValueError("Invalid normal calibration")
    variants = {
        f"{split}_{metric}_{width}": prior.copy()
        for split in limits
        for metric in ("peak", "mass")
        for width in (1, 5, 9)
    }
    for k, (truth, maps) in stage["images"].items():
        if maps.keys() - variants.keys():
            raise ValueError("Unknown decision")
        for split in limits:
            for metric in ("peak", "mass"):
                pairs = [maps.get(f"{split}_{metric}_{w}", [0, 0]) for w in (1, 5, 9)]
                for (a, b), (c, d) in itertools.pairwise(pairs):
                    if not 0 <= c - a <= d - b or bool(b) != bool(d):
                        raise ValueError("Inconsistent mask growth")
        if not prior[k][2]:
            for mode, pair in maps.items():
                variants[mode][k] = [truth, *pair]
    return {"before": prior, **variants, "selected": variants["train_peak_1"]}


def run(root, fits=None, *, return_rows=False):
    base = previous(root, return_rows=True)
    records = read(root / "normal_parts_fragment_search_results.json.xz")
    checks = read(fits) if fits is not None else None
    if base.keys() != records.keys() or (
        checks is not None and checks.keys() != base.keys()
    ):
        raise ValueError("Different training seeds")
    result = {}
    for s, prior in base.items():
        modes = compare(prior, records[s])
        if checks is not None:
            verify_live(checks[s], "mobile", modes["selected"])
        result[s] = (
            modes["selected"]
            if return_rows
            else {k: summarize(v) for k, v in modes.items()}
        )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", type=Path)
    print(json.dumps(run(Path("."), parser.parse_args().live), allow_nan=False))

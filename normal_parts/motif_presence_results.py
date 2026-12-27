"""Reproduce the two object baselines and compare learned evidence at each shortage."""

import json
import lzma
import sys
from math import isfinite
from pathlib import Path

from .object_quantity_results import baseline, describe, pooled, read, validate


def replay(rows, control, records, threshold, mask):
    if control.keys() != rows.keys() or records.keys() != {
        n for n, r in control.items() if r is not None
    }:
        raise ValueError("Different collection coverage")
    result = {name: r.copy() for name, r in rows.items()}
    for n, r in records.items():
        prev = control[n]["images"]
        if prev.keys() != rows[n].keys() or r["images"].keys() != {
            k for k, (_, opts) in prev.items() if "short" in opts
        }:
            raise ValueError("Different candidate coverage")
        a, b = r["limits"]
        if not (isfinite(a) and isfinite(b)):
            raise ValueError("Nonfinite limits")
        cutoff = {"never": float("inf"), "spare": a, "mid": (a + b) / 2, "weak": b}[
            threshold
        ]
        for k, (truth, opts) in prev.items():
            validate(rows[n][k], truth)
            if "short" in opts:
                score, masks = r["images"][k]
                if not isfinite(score):
                    raise ValueError("Nonfinite response")
                for m in masks.values():
                    validate([truth, *m], truth)
                if score > cutoff:
                    if mask == "prior":
                        continue
                    result[n][k] = [truth, *masks[mask]]
                else:
                    result[n][k] = [truth, *opts["short"]]
            elif "layout_confident" in opts:
                result[n][k] = [truth, *opts["layout_confident"]]
            validate(result[n][k], truth)
    return result


if __name__ == "__main__":
    control = read(Path("normal_parts_object_partition.xz"))
    path = Path("normal_parts_motif_presence.xz")
    data = (
        {
            f"{seed}_{aug}": read(Path(sys.argv[1]) / f"{seed}_{aug}.xz")
            for seed in control
            for aug in (0, 1)
        }
        if len(sys.argv) > 1
        else read(path)
    )
    for seed, source in control.items():
        rows = baseline(seed)
        for aug in (0, 1):
            record = data[f"{seed}_{aug}"]
            for threshold in ("never", "spare", "mid", "weak"):
                for mask in ("material", "missing", "prior"):
                    if threshold == "never" and mask != "material":
                        continue
                    new = replay(rows, source, record, threshold, mask)
                    print(
                        seed,
                        aug,
                        threshold,
                        mask,
                        describe(pooled(new)),
                        describe(new["screw_bag"]),
                    )
    if len(sys.argv) > 1:
        with lzma.open(path, "wt") as f:
            json.dump(data, f, allow_nan=False)

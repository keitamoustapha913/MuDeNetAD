"""Estimate sensitivity of pooled Dice to the images included in this benchmark."""

import argparse
import json
from pathlib import Path

import numpy as np

from .audit import GOALS
from .evidence_context_results import verify


def dice(counts):
    t, h, p = np.moveaxis(counts, -1, 0)
    return 200 * h / (t + p)


def sensitivity(rows, group, *, draws=5000, seed=42):
    """Resample whole images within each evaluation split, keeping split sizes fixed."""
    rng = np.random.default_rng(seed)
    keys = sorted(
        k for k in rows if group == "combined" or k.startswith(("good/", group + "/"))
    )
    values = np.asarray([rows[k] for k in keys], np.int64)
    total = values.sum(0)
    omit = dice(total - values)
    samples = np.zeros((draws, 3), np.int64)
    for stratum in sorted({k.split("/")[0] for k in keys}):
        data = values[[k.split("/")[0] == stratum for k in keys]]
        for i in range(0, draws, 250):
            block = samples[i : i + 250]
            idx = rng.integers(len(data), size=(len(block), len(data)))
            block += data[idx].sum(1)
    scores = dice(samples)
    return {
        "images": len(keys),
        "pooled": float(dice(total)),
        "leave_one_out_min": float(omit.min()),
        "leave_one_out_max": float(omit.max()),
        "leave_one_out_failures": int((omit <= 100 * GOALS[group]).sum()),
        "bootstrap_95": np.percentile(scores, [2.5, 97.5]).tolist(),
        "bootstrap_pass_fraction": float((scores > 100 * GOALS[group]).mean()),
    }


def report(archive, root):
    data = verify(archive, root)
    return {
        name: {
            seed: {g: sensitivity(rows, g) for g in GOALS}
            for seed, rows in pairs.items()
        }
        for name, pairs in data.items()
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."))
    args = parser.parse_args()
    archive = json.loads(
        (args.root / "normal_parts_evidence_context_results.json").read_text()
    )
    print(json.dumps(report(archive, args.root), indent=2, allow_nan=False))

"""Resample complete test images to measure sensitivity to the benchmark mix."""

import argparse
import json
from pathlib import Path

import numpy as np

from .audit import GOALS
from .benchmark import summarize


def weights(count, draws, rng):
    """Keep the original number of examples in each stratum."""
    if count < 1:
        raise ValueError("Empty stratum")
    return rng.multinomial(count, np.full(count, 1 / count), size=draws)


def scores(rows, multiplicity):
    """Pooled Dice includes clean false positives. Mean Dice uses defects only."""
    data = np.asarray(rows, dtype=np.float64)
    hits, predicted, truth = data.T
    defective = truth > 0
    numerator = 2 * hits
    denominator = predicted + truth
    pooled = (multiplicity @ numerator) / (multiplicity @ denominator)
    subset = multiplicity[:, defective]
    mean = (subset @ (numerator[defective] / denominator[defective])) / subset.sum(1)
    return pooled, mean


def interval(samples):
    return np.quantile(samples, [0.025, 0.975]).tolist()


def compare(runs, baseline, *, draws=5000, seed=42):
    """Pair models and random seeds on the very same resampled images."""
    if draws < 1:
        raise ValueError("Need a positive number of resamples")
    summarize(runs)
    summarize(baseline)
    result = {"draws": draws, "seed": seed, "products": {}}
    for product, records in sorted(runs.items()):
        prior = baseline[product]
        if records.keys() != prior.keys():
            raise ValueError(f"Different seeds for {product}")
        ref = next(iter(records.values()))["counts"]
        for old in prior.values():
            if old["counts"].keys() != ref.keys() or any(
                old["counts"][key][2] != row[2] for key, row in ref.items()
            ):
                raise ValueError(f"Different test images or masks for {product}")
        # Reset per product so a subset reproduces its rows from a larger run.
        rng = np.random.default_rng(seed)
        strata = {}
        for group in ("good", "logical_anomalies", "structural_anomalies"):
            keys = sorted(k for k in ref if k.startswith(group + "/"))
            strata[group] = (keys, weights(len(keys), draws, rng))
        output = result["products"][product] = {s: {} for s in records}
        for group, target in GOALS.items():
            blocks = [
                v
                for k, v in strata.items()
                if k in ("good", group) or group == "combined"
            ]
            keys = [key for names, _ in blocks for key in names]
            multiplicity = np.hstack([w for _, w in blocks]).astype(float)
            for s, record in records.items():
                current, old = [
                    scores([r["counts"][k] for k in keys], multiplicity)
                    for r in (record, prior[s])
                ]
                output[s][group] = {
                    "pooled": interval(current[0]),
                    "mean": interval(current[1]),
                    "pooled_change": interval(current[0] - old[0]),
                    "mean_change": interval(current[1] - old[1]),
                    "above_target": int((current[0] > target).sum()),
                }
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("current", type=Path)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("--draws", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    output = compare(
        json.loads(args.current.read_text())["runs"],
        json.loads(args.baseline.read_text())["runs"],
        draws=args.draws,
        seed=args.seed,
    )
    print(json.dumps(output, allow_nan=False, indent=2))

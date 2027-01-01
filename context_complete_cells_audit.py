"""Verify direct predictions against earlier counts and measure seed sensitivity."""

from collections import Counter
from pathlib import Path

from context_absence_audit import prior, summary
from context_absence_guard_audit import audit as validate
from context_density_audit import supplement
from moving_evidence_audit import baseline, load


def reference(seed):
    data = load("context_spatial_results.txt")
    list(validate(data))
    product, old = prior(str(seed))
    [runs] = [r for name, r in data if name == product]
    _, peak, mass = runs[str(seed)][2]
    joint = {
        k: peak[k] if k in mass and k in peak else [n, 0, 0]
        for k, (n, _, _) in old.items()
    }
    return supplement(old, joint)


def checked(rows, truth, expected=None):
    if rows.keys() != truth.keys():
        raise ValueError("Different photographs")
    predictions = {}
    for k, (route, counts) in rows.items():
        n, h, p = counts
        if (
            route
            not in {"clear", "color", "cells", "brightness", "direction", "absence"}
            or (route == "clear") != (p == 0)
            or n != truth[k]
            or not 0 <= h <= min(n, p)
        ):
            raise ValueError(f"Invalid record for {k}")
        predictions[k] = counts
    if expected is not None and predictions != expected:
        raise ValueError(
            [k for k, v in predictions.items() if expected.get(k) != v][:10]
        )
    return predictions


def audit():
    truth = baseline(Path("paired_fresh_42.txt").read_text().splitlines())["pushpins"]
    for seed, second in ((42, 7), (7, 42), (13, 29), (29, 13)):
        [data] = load(f"context_complete_cells_{seed}.txt")
        if data[:3] != ["pushpins", seed, second]:
            raise ValueError("Unexpected fit")
        rows = data[-1]
        scores = checked(rows, truth, reference(seed) if seed in (42, 7) else None)
        yield seed, second, *summary({"pushpins": scores})
        for category in ("good", "logical_anomalies", "structural_anomalies"):
            group = [
                (r, v) for k, (r, v) in rows.items() if k.startswith(category + "/")
            ]
            used = Counter(r for r, _ in group)
            hits = Counter(r for r, v in group if v[1])
            errors = Counter()
            for r, (n, h, p) in group:
                errors[r] += n + p - 2 * h
            yield (
                seed,
                category,
                {r: (used[r], hits[r], errors[r]) for r in sorted(used)},
            )


if __name__ == "__main__":
    for row in audit():
        print(*row)

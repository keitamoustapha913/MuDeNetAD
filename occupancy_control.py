"""Simulate a conserved quantity split across two distant zones."""

import json
import sys

import numpy as np
import torch

from moving_groups import Appearance
from occupancy_completion import Occupancy, discrepancy
from stable_appearance import StableAppearance


def examples(n, seed, paired=True):
    if n <= 0 or n % 3:
        raise ValueError("Use a positive multiple of three examples")
    rng = np.random.default_rng(seed)
    counts = np.tile([1, 2, 3], n // 3)
    other = 4 - counts
    if not paired:
        other = rng.permutation(other)
    cells = np.zeros((n, 32, 32, 3), "f") + 0.3
    for i, (a, b) in enumerate(zip(counts, other, strict=True)):
        for start, count in [(4, a), (24, b)]:
            # Distinct cells separated by a one-cell gap.
            positions = np.array([[0, 0], [0, 2], [2, 0], [2, 2]])
            y, x = positions[rng.permutation(4)[:count]].T
            cells[i, start + y, start + x] = [0.85, 0.1, 0.25]
    cells += rng.normal(0, 0.01, cells.shape).astype("f")
    return cells


def exchange(cells):
    altered = cells.copy()
    altered[:, 24:28, 24:28] = np.roll(cells[:, 24:28, 24:28], 1, axis=0)
    return altered


def check(train, valid, test, seed, encoder=Appearance):
    detector = Occupancy(train, valid, seed, encoder=encoder)
    clean = detector.transform(test)
    changed = detector.transform(exchange(test))
    assert np.array_equal(np.roll(clean[:, 54], 1, axis=0), changed[:, 54])
    out = {}
    for name, pred in detector.expected(clean).items():
        other = detector.expected(changed)[name]
        original = discrepancy(clean, pred)
        modified = discrepancy(changed, other)
        active = modified > detector.cutoffs[name]
        out[name] = {
            "healthy": int((original > detector.cutoffs[name]).any(1).sum()),
            "detected": int(active.any(1).sum()),
            "altered_zone": int(active[:, 54].sum()),
            "partner_zone": int(active[:, 9].sum()),
            "unrelated_zones": int(np.delete(active, [9, 54], axis=1).sum()),
            "clean_error": float(original[:, 54].mean()),
            "changed_error": float(modified[:, 54].mean()),
            "total": len(test),
        }
    return out


if __name__ == "__main__":
    torch.set_num_threads(1)
    valid = examples(90, 123)
    test = examples(90, 456)
    encoder = StableAppearance if "--stable" in sys.argv else Appearance
    report = {
        f"{seed}_{paired}": check(
            examples(300, 100, paired), valid, test, seed, encoder
        )
        for seed in [42, 7]
        for paired in [True, False]
    }
    print(json.dumps(report, allow_nan=False))

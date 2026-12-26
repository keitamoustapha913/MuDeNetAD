"""Measure how much of the remaining pixel error varies across training starts."""

import json
import sys
from pathlib import Path

from .strip_progress import comparison
from .substance_results import summarize
from .warning_cache import score, verified_masks


def measure(dataset, cache, rows):
    pairs = [
        verified_masks(dataset, cache, s, {"images": rows[s]}) for s in ("42", "7")
    ]
    counts = {}
    for (k, _, a, t), (j, _, b, _) in zip(*pairs, strict=True):
        if k != j:
            raise ValueError("Unmatched test images")
        counts[k] = score(a & b, t)
    return counts


def analyze(rows, intersections):
    a, b = rows["42"], rows["7"]
    if not a.keys() == b.keys() == intersections.keys():
        raise ValueError("Unmatched masks")
    from .substance_results import combine

    union = {k: combine(a[k], b[k], intersections[k]) for k in a}
    modes = {"intersection": intersections, "union": union}
    for cutoff in (0.0, 0.1, 0.25, 0.5):
        modes[str(cutoff)] = {
            k: union[k]
            if intersections[k][2] > cutoff * union[k][2]
            else intersections[k]
            for k in a
        }
    # Diagnostic upper bound using truth only on disputed pixels.
    modes["oracle"] = {
        k: [t, h, h + intersections[k][2] - intersections[k][1]]
        for k, (t, h, _) in union.items()
    }
    return {name: summarize(data) for name, data in modes.items()}


if __name__ == "__main__":
    rows = comparison(Path("."))[0]
    shared = measure(Path(sys.argv[1]), Path(sys.argv[2]), rows)
    print(json.dumps(analyze(rows, shared)))

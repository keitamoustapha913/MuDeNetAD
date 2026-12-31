"""Reconcile the boundary and foreground contributions to each broad warning."""

import json
import sys
from pathlib import Path

METHODS = ("support", "original", "original_fit", "rotated", "rotated_fit")


def dice(row):
    n, h, a = row
    return 200 * h / (n + a)


def assess(reference, live, rows):
    if set(rows) != set(live) or not set(rows) <= set(reference):
        raise ValueError("Unmatched forecast")
    for key, options in rows.items():
        if set(options) != set(METHODS) or options["original"] != live[key]:
            raise ValueError("Unmatched foreground")
        _, h, a = options["support"]
        for truth, hit, size in options.values():
            if (
                truth != reference[key][0]
                or not 0 <= hit <= min(truth, size)
                or not 0 <= h - hit <= a - size
            ):
                raise ValueError("Invalid subset")
    for method in ("prior", *METHODS):
        scores = []
        effects = [0, 0]
        for key, row in reference.items():
            current = rows[key][method] if key in rows and method != "prior" else row
            if key in rows:
                delta = dice(current) - dice(live[key])
                if delta:
                    effects[int(delta > 0)] += 1
            scores.append(current)
        pooled = dice(list(map(sum, zip(*scores, strict=True))))
        mean = sum(dice(r) for r in scores if r[0]) / sum(r[0] > 0 for r in scores)
        yield method, pooled, mean, effects


if __name__ == "__main__":
    live = {
        (p, s): rows
        for p, s, _, rows in map(
            json.loads, Path("forecast_live_results.txt").read_text().splitlines()
        )
    }
    for p, s, training, validation, levels, rows in map(json.loads, sys.stdin):
        ref = {
            k: list(map(int, (n, h, a)))
            for q, k, n, _, _, h, a in map(
                str.split, Path(f"paired_fresh_{s}.txt").read_text().splitlines()
            )
            if q == p and k.split("/")[0] in ("good", "logical_anomalies")
        }
        print(s, training, validation, levels)
        case = "logical_anomalies/113"
        for method, pooled, mean, effects in assess(ref, live[p, s], rows):
            r = ref[case] if method == "prior" else rows[case][method]
            print(
                method, round(pooled, 4), round(mean, 4), effects, r, round(dice(r), 4)
            )

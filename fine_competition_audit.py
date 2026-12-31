"""Check that the restricted searches use the same full-scene predictions."""

import json
import math
import sys
from pathlib import Path


def load(path):
    rows = list(map(json.loads, path.read_text().splitlines()))
    if len(rows) != 5 or len(dict(rows)) != 5:
        raise ValueError("Expected five distinct products")
    return dict(rows)


def summarize(reference, experiment):
    earlier = load(reference)
    current = load(experiment)
    if set(current) != set(earlier):
        raise ValueError("Unexpected product")
    output = {}
    for seed in ["42", "7"]:
        output[seed] = {}
        for group in ["synthetic", "structural_anomalies"]:
            n = 0
            totals = [0.0, 0.0, 0.0]
            hits = [0, 0, 0]
            for product, report in current.items():
                old = earlier[product][seed][group]
                row = report[seed][group]
                if (
                    row["n"] != old["n"]
                    or row["hits"][-1] != old["peak_hits"]
                    or not math.isclose(
                        row["dice"][-1], old["best_mean"], abs_tol=1e-8, rel_tol=0
                    )
                ):
                    raise ValueError("Full-image comparison changed")
                for metric, max_value in [("hits", row["n"]), ("dice", 100)]:
                    a, b, c = row[metric]
                    if not max_value >= a >= b >= c >= 0:
                        raise ValueError("Invalid nested search")
                n += row["n"]
                for i in range(3):
                    totals[i] += row["dice"][i] * row["n"]
                    hits[i] += row["hits"][i]
            output[seed][group] = {
                "n": n,
                "dice": [v / n for v in totals],
                "hits": hits,
            }
    return output


if __name__ == "__main__":
    print(json.dumps(summarize(*map(Path, sys.argv[1:])), allow_nan=False))

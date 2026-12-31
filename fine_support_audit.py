"""Check proposal limits against the previous test counts and known annotation sizes."""

import json
import lzma
import sys
from pathlib import Path

import numpy as np


def read(path):
    with lzma.open(path, "rt") if path.suffix == ".xz" else path.open() as stream:
        rows = list(map(json.loads, stream))
    if len(dict(rows)) != len(rows):
        raise ValueError("Duplicate collection")
    return dict(rows)


def summarize(rows):
    x = np.array(rows)
    return [
        {
            "n": len(rows),
            "overlap": int((hits > 0).sum()),
            "pixel_coverage": float(100 * hits.sum() / actual.sum()),
            "best_mean": float(best.mean()),
            "regions": int(num.sum()),
        }
        for actual, hits, _, num, best in x.transpose(1, 2, 0)
    ]


def audit(reference, proposals, support):
    expected = {}
    for line in reference.read_text().splitlines()[1:]:
        product, key, n, _, _ = line.split()
        if key.startswith("structural_anomalies/"):
            expected.setdefault(product, {})[key.split("/")[1]] = int(n)
    candidates = read(support)
    predictions = read(proposals)
    if candidates.keys() != expected.keys() or predictions.keys() != expected.keys():
        raise ValueError("Missing product")
    output = {}
    all_rows = []
    for product, rows in candidates.items():
        if rows.keys() != expected[product].keys():
            raise ValueError("Missing photo")
        for stem, row in rows.items():
            n = expected[product][stem]
            if len(row) != 3:
                raise ValueError("Missing cutoff")
            prev_hits = prev_area = 0
            for actual, hits, area, num, best in row:
                if (
                    actual != n
                    or not prev_hits <= hits <= n
                    or not prev_area <= area
                    or not hits <= area
                    or not 0 <= num <= area
                    or not 0 <= best <= 200 * hits / (n + hits) + 1e-8
                ):
                    raise ValueError("Invalid support")
                prev_hits, prev_area = hits, area
            for method in predictions[product]["results"].values():
                actual, h, p = method["alerts"].get(
                    "structural_anomalies/" + stem, [n, 0, 0]
                )
                if (
                    actual != n
                    or h > row[0][1]
                    or p > row[0][2]
                    or 200 * h / (n + p) > row[0][-1] + 1e-8
                ):
                    raise ValueError("Prediction exceeds proposal limit")
        all_rows.extend(rows.values())
        output[product] = summarize(list(rows.values()))
    output["all"] = summarize(all_rows)
    return output


if __name__ == "__main__":
    print(json.dumps(audit(*map(Path, sys.argv[1:])), allow_nan=False))

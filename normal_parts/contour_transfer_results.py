"""Compare the same six outlines without changing the existing alarm policy."""

import numpy as np

from .cohort_outline_check import OUTPUT as PREVIOUS
from .cohort_results import ARCHIVE, read, validate
from .contour_transfer_check import OUTPUT


def verify(data, record, selected):
    if data.keys() != record.keys():
        raise ValueError("Different products")
    for n, r in record.items():
        expected = {
            k: [a, b] for k, (a, _, b) in data[n]["images"].items() if b is not None
        }
        if expected.keys() != r["test"].keys() or not r["validation"]:
            raise ValueError("Missing comparisons")
        for k, row in r["test"].items():
            if row[:2] != expected[k]:
                raise ValueError("Different upstream proposal")
            if k in selected.get(n, {}) and row[2] != selected[n][k][-1]:
                raise ValueError("Different reference outline")
        for row in [*r["validation"], *r["test"].values()]:
            if len(row) != 7:
                raise ValueError("Missing method")
            for pair in row[1:]:
                if len(pair) != 2:
                    raise ValueError("Invalid pair")
                validate([row[0], *pair], row[0])


def mean(rows):
    return np.mean(
        [[200 * h / (a + p) for h, p in pairs] for a, *pairs in rows],
        axis=0,
    ).round(2)


if __name__ == "__main__":
    archive = read(ARCHIVE)
    previous = read(PREVIOUS)
    print("proposal, color, pooled neural, padded, held-out neural, padded")
    for seed, record in read(OUTPUT).items():
        selected = previous[seed]
        verify(archive[seed]["second"], record, selected)
        cases = [row for r in record.values() for row in r["validation"]]
        print(seed, "synthetic", len(cases), mean(cases))
        for n, r in record.items():
            print(n, mean(r["validation"]))
        for group in ("structural_anomalies", "logical_anomalies", "good"):
            rows = [
                row
                for r in record.values()
                for k, row in r["test"].items()
                if k.startswith(group + "/")
            ]
            print(
                group,
                len(rows),
                mean(rows)
                if group != "good"
                else np.sum([[p > 0 for h, p in row[1:]] for row in rows], axis=0),
            )
        for n, d in selected.items():
            for k in d:
                print(n, k, mean([record[n]["test"][k]]))

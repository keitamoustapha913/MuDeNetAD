"""Recount path masks, with and without whole-frame annotations."""

import argparse
import json
from pathlib import Path

from .linked_scan_results import metrics


def compare(rows):
    records = {k: {**v, "prior": v["vacant"]} for k, v in rows.items()}
    for key, v in records.items():
        if v["recolored"][1] and v["path"][1]:
            raise ValueError(f"Conflicting path labels at {key}")
        if v["path"] != v["range"] and not v["recolored"][1]:
            raise ValueError(f"Missing appearance evidence at {key}")
    # Subset for reporting only. Fitting and inference never see image IDs.
    absent = {
        k: records[k] for k in (f"logical_anomalies/{i:03}" for i in range(21, 33))
    }
    return {
        m: (
            metrics(records, m),
            metrics(records, m, exclude_full=True),
            metrics(absent, m),
            sum(v["truth"] - v[m][0] for v in absent.values()),
        )
        for m in ("vacant", "straight", "unpaired", "range", "path")
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    for seed, rows in json.loads(args.archive.read_text())[
        "splicing_connectors"
    ].items():
        for method, (full, local, missing, misses) in compare(rows).items():
            print(
                seed,
                method,
                full,
                "excluding whole frames",
                local,
                "missing",
                missing,
                "uncovered",
                misses,
            )
        for key, row in rows.items():
            h, p = row["recolored"]
            if p:
                print(
                    seed,
                    key,
                    "prior",
                    row["vacant"],
                    "texture",
                    h,
                    p,
                    "Dice",
                    round(200 * h / (p + row["truth"]), 2),
                )

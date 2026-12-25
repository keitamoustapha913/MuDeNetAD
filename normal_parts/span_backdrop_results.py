"""Audit the type assigned to each interruption and the union of both outputs."""

import argparse
import json
from pathlib import Path

import numpy as np

from .linked_scan_results import metrics


def audit(rows, details):
    events = details.get("images", {})
    if not events.keys() <= rows.keys():
        raise ValueError("Unexpected interruption")
    for key, row in rows.items():
        if key in events:
            h, p, _, net, mean = events[key]
            refs = np.array(details["references"])
            use = (np.array([net, mean]) <= refs.mean(0)) | (refs[0] >= refs[1])
            for flag, field in zip(use, ("exposed", "flat"), strict=True):
                if row[field] != row["continuity" if flag else "combined"]:
                    raise ValueError("Reclassification mismatch")
            if row["combined"][1] == 0 and row["continuity"] != [h, p]:
                raise ValueError("Patch mismatch")
        elif row["continuity"] != row["combined"] or row["exposed"] != row["combined"]:
            raise ValueError("Unrecorded interruption")
        if any(
            a + b != c
            for a, b, c in zip(row["surface"], row["routed"], row["all"], strict=True)
        ):
            raise ValueError("Lost material pixels")
        for field in ("continuity", "shifted", "routed", "exposed"):
            h, p = row[field]
            t, q = row["all"]
            if not (
                0 <= h <= min(row["truth"], p)
                and 0 <= t - h <= q - p
                and t <= row["truth"]
                and q <= row["area"]
            ):
                raise ValueError("Impossible union")


def surface_counts(rows):
    changed = [
        v
        for k, v in rows.items()
        if k.startswith("structural_anomalies/") and v["surface"][1]
    ]
    return {
        "images": len(changed),
        "overlap": sum(v["surface"][0] > 0 for v in changed),
        "hits": sum(v["surface"][0] for v in changed),
        "pixels": sum(v["surface"][1] for v in changed),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("backdrop", type=Path)
    args = parser.parse_args()
    details = json.loads(args.backdrop.read_text())
    for name, runs in json.loads(args.archive.read_text()).items():
        for seed, rows in runs.items():
            audit(rows, details[name][seed])
            if not details[name][seed]:
                continue
            for key in (
                "continuity",
                "flat",
                "exposed",
                "shifted",
                "unrestricted",
                "routed",
                "all",
            ):
                print(
                    name,
                    seed,
                    key,
                    metrics(rows, key),
                    metrics(rows, key, exclude_full=True),
                )
            print(name, seed, surface_counts(rows))

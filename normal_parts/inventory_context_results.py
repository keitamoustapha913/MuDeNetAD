"""Recount all logical and clean images and test sensitivity to large defects."""

import argparse
import json
from pathlib import Path

import numpy as np


def metrics(images, method):
    h = p = t = clean = structural = overlap = changed = 0
    values = []
    for key, item in images.items():
        hit, size, roles = item[method]
        truth = item["foreground"]
        if not 0 <= hit <= min(size, truth):
            raise ValueError(f"Inconsistent overlap for {key}")
        if key.startswith("structural_anomalies/"):
            structural += int(size > 0)
            continue
        if key.startswith("good/"):
            clean += int(size > 0)
        elif truth:
            values.append(2 * hit / (size + truth))
            overlap += int(hit > 0)
        changed += int(roles != item["prior"][2])
        h += hit
        p += size
        t += truth
    return {
        "dice": 2 * h / (p + t) if p + t else None,
        "mean": float(np.mean(values)) if values else None,
        "logical": len(values),
        "overlap": overlap,
        "clean": clean,
        "structural": structural,
        "changed": changed,
        "hits": h,
        "predicted": p,
        "foreground": t,
    }


def report(images):
    result = {
        name: metrics(images, name)
        for name in ("prior", "local", "joint", "joint_validation", "local_validation")
    }
    # Rank by the reference only. Use the same reduced set for every method.
    logical = [key for key in images if key.startswith("logical_anomalies/")]
    largest = sorted(logical, key=lambda k: (-images[k]["foreground"], k))[:5]
    subset = {key: item for key, item in images.items() if key not in largest}
    result["largest"] = largest
    result["without_largest"] = {
        m: metrics(subset, m) for m in ("prior", "local", "joint")
    }
    return result


def compare(runs):
    return {
        name: {
            seed: {
                percent: report(result["images"])
                for percent, result in run.get("conditions", {}).items()
            }
            for seed, run in records.items()
        }
        for name, records in runs.items()
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    print(
        json.dumps(
            compare(json.loads(args.archive.read_text())), allow_nan=False, indent=2
        )
    )

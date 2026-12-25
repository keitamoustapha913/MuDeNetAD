"""Separate exposure statistics, shared illumination and independent view training."""

import argparse
import json
from pathlib import Path

import numpy as np

from .exposure_check import REPEATS
from .exposure_results import audit
from .landmark_contrast_results import metrics


def run(root, archive):
    def load(name):
        return json.loads((root / f"normal_parts_{name}_results.json").read_text())

    base = load("ray_inventory")
    context = load("ray_context")
    old = load("landmark_contrast")
    data = (
        {s: json.loads((archive / f"{s}.json").read_text()) for s in base}
        if archive.is_dir()
        else json.loads(archive.read_text())
    )
    if data.keys() != base.keys():
        raise ValueError("Missing landmark seed")
    results = {}
    p = "splicing_connectors"
    for s, record in data.items():
        if set(record) != {p} or set(record[p]) != {str(i) for i in REPEATS}:
            raise ValueError("Incomplete network trials")
        for trial, methods in record[p].items():
            evidence, rows = audit(
                methods, base[s][p], context[s][p], old[s][p], repeat=True
            )
            for mode, e in evidence.items():
                scores = metrics(rows[mode + "_joint"])
                result = {
                    "slots": len(e["slots"]),
                    "stress": e["active"],
                    "all": e["all"],
                    "mean": scores["mean"],
                    "misses": scores["misses"],
                }
                results.setdefault(mode, {})[s + "/" + trial] = result
    if archive.is_dir():
        return data
    return {
        m: {
            "trials": r,
            "averages": {
                k: np.mean([a[k] for a in r.values()], axis=0).tolist()
                for k in next(iter(r.values()))
            },
        }
        for m, r in results.items()
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "archive",
        nargs="?",
        type=Path,
        default=Path("normal_parts_exposure_repeat_results.json"),
    )
    print(
        json.dumps(
            run(Path("."), parser.parse_args().archive),
            allow_nan=False,
            separators=(",", ":"),
        )
    )

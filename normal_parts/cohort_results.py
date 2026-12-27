"""Measure simulated exchange ranking separately from real localization."""

import json
import lzma
import sys
from pathlib import Path

import numpy as np

from .cohort import MODES
from .five_product_audit import audit
from .flank_results import read, validate
from .habitat import select_focus
from .habitat_focus_results import ARCHIVE as FOCUS
from .habitat_focus_results import before
from .habitat_focus_results import replay as focus
from .habitat_trim import ARCHIVE as TRIM
from .habitat_trim import replay as trim

ARCHIVE = Path("normal_parts_cohort.xz")


def ranking(images, group):
    positives = [v[1][2] for k, v in images.items() if k.startswith(group + "/")]
    negatives = [v[1][2] for k, v in images.items() if k.startswith("good/")]
    diffs = np.subtract.outer(positives, negatives)
    return float(np.mean(diffs > 0) + 0.5 * np.mean(diffs == 0))


def replay(rows, data, *, alone=False, factor=0.9):
    if data.keys() != rows.keys():
        raise ValueError("Different collections")
    out = {n: d.copy() for n, d in rows.items()}
    for n, r in data.items():
        cut = np.asarray(r["limits"])
        if cut.shape != (3,) or not np.isfinite(cut).all() or min(cut) < 0:
            raise ValueError("Invalid normal calibration")
        a, b, t = r["comparison"]
        if min(a, b) < 0 or t < 1 or a + b > t:
            raise ValueError("Invalid validation comparison")
        if r["images"].keys() != rows[n].keys():
            raise ValueError("Different photos")
        for k, (truth, v, counts) in r["images"].items():
            old = rows[n][k]
            validate(old, truth)
            if len(v) != 3 or not np.isfinite(v).all() or min(v) < 0:
                raise ValueError("Invalid proposal scores")
            if (v[2] > cut[2]) != (counts is not None):
                raise ValueError("Inconsistent proposal")
            if counts is not None:
                if len(counts) != 2:
                    raise ValueError("Invalid counts")
                validate([truth, *counts], truth)
            if alone or not old[2]:
                alarm = select_focus(v, cut, factor=factor) is not None
                out[n][k] = [truth, *counts] if alarm else [truth, 0, 0]
    return out


def describe(data):
    for n, r in data.items():
        wins, ties, total = r["comparison"]
        yield (
            n,
            100 * (wins + 0.5 * ties) / total,
            100 * ranking(r["images"], "structural_anomalies"),
            100 * ranking(r["images"], "logical_anomalies"),
        )


def baseline(seed, base):
    return trim(base, focus(base, read(FOCUS)[seed]), read(TRIM)[seed])


if __name__ == "__main__":
    records = {} if len(sys.argv) > 1 else read(ARCHIVE)
    for seed in ("42", "7"):
        base = before(seed)
        prior = baseline(seed, base)
        if len(sys.argv) > 1:
            records[seed] = {
                mode: {
                    n: read(Path(sys.argv[1]) / f"{n}{seed}_{mode}.xz") for n in prior
                }
                for mode in (*MODES, "second")
            }
        for mode in (*MODES, "second"):
            data = records[seed][mode]
            results = list(describe(data))
            print(seed, mode, "macro", np.mean([r[1:] for r in results], 0).round(2))
            for n, *scores in results:
                print(n, np.round(scores, 2))
            for kind, old in [("alone", base), ("replace", base), ("extend", prior)]:
                out = replay(old, data, alone=kind == "alone")
                changes = [
                    (n, k, v)
                    for n, d in out.items()
                    for k, v in d.items()
                    if old[n][k] != v
                ]
                for n, g, (score, mean, miss, alarms, ok) in audit(out):
                    if n == "all" and g == "structural_anomalies":
                        print(
                            seed,
                            mode,
                            kind,
                            round(score, 3),
                            round(mean, 3),
                            miss,
                            alarms,
                            len(changes),
                            changes[:4] if kind != "alone" else "",
                        )
    if len(sys.argv) > 1:
        with lzma.open(ARCHIVE, "wt") as f:
            json.dump(records, f, allow_nan=False)

"""Measure learned context selection on the original reflection proposals."""

import json
import lzma
import math
import sys
from pathlib import Path

from .luster_results import RESULT, baseline, describe, fill_silent, pooled, read

ARCHIVE = Path("normal_parts_highlight_context.json.xz")


def accepted(original, observed, cutoff):
    if original["images"].keys() != observed["images"].keys():
        raise ValueError("Incomplete coverage")
    images = {}
    for k, (truth, opts) in original["images"].items():
        t, actual = observed["images"][k]
        if truth != t or ("average" in opts) != (k in observed["scores"]):
            raise ValueError("Proposal coverage changed")
        scores = observed["scores"].get(k)
        if scores is not None and (
            len(scores) != 2 or not all(map(math.isfinite, scores))
        ):
            raise ValueError("Invalid pair of scores")
        pick = bool(scores and min(scores) > cutoff)
        if pick and actual.get("both") != opts.get("body"):
            raise ValueError("Different proposed outline")
        images[k] = [truth, actual if pick else {}]
    return {"images": images}


def compare(rows, data, start):
    candidates = read(RESULT)
    for training, odds in [
        ("uniform", 1),
        ("hard", 1),
        ("hard", 2),
        ("hard", 4),
        ("hard", 8),
    ]:
        new = {}
        changes = {}
        for name, old in rows.items():
            key = f"{name}_{start}"
            rec = accepted(candidates[key], data[training][key], math.log(odds))
            new[name] = fill_silent(old, rec, "both")
            for k, v in new[name].items():
                if v != old[k]:
                    changes[name + "/" + k] = v
        print(training, odds, describe(pooled(new)), changes)


if __name__ == "__main__":
    rows = baseline(1042)
    if len(sys.argv) > 1:
        data = {
            kind: {
                f"{name}_{s}": read(Path(folder) / f"{name}_{s}.xz")
                for name in rows
                for s in (42, 13)
            }
            for kind, folder in zip(["uniform", "hard"], sys.argv[1:], strict=True)
        }
    else:
        data = read(ARCHIVE)
    for group, base in [(1042, rows), (42, baseline(42))]:
        for start in (42, 13):
            print(group, start)
            compare(base, data, start)
    if len(sys.argv) > 1:
        with lzma.open(ARCHIVE, "wt") as f:
            json.dump(data, f, allow_nan=False)

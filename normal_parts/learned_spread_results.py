"""Audit whole-frame predictions against both standalone baselines."""

import json
import lzma
import sys
from math import isfinite
from pathlib import Path

from .learned_spread import collapsed
from .motif_presence_results import baseline, describe, pooled, read, replay


def previous(seed):
    control = read(Path("normal_parts_object_partition.xz"))
    data = read(Path("normal_parts_motif_presence.xz"))
    return replay(baseline(seed), control[seed], data[seed + "_0"], "spare", "material")


def apply(old, data, mode):
    if old.keys() != data.keys():
        raise ValueError("Different collections")
    result = {}
    for name, rows in old.items():
        r = data[name]
        if rows.keys() != r["images"].keys():
            raise ValueError("Different images")
        result[name] = {}
        for k, row in rows.items():
            ratios = r["images"][k]
            if len(ratios) != 3 or not all(isfinite(x) and x >= 0 for x in ratios):
                raise ValueError("Invalid spread")
            t = row[0]
            if not 0 <= t <= r["area"]:
                raise ValueError("Invalid area")
            result[name][k] = [t, t, r["area"]] if collapsed(ratios, mode) else row
    return result


if __name__ == "__main__":
    path = Path("normal_parts_learned_spread.xz")
    data = {} if len(sys.argv) > 1 else read(path)
    for seed in ("42", "7"):
        old = previous(seed)
        if len(sys.argv) > 1:
            data[seed] = {
                name: json.loads((Path(sys.argv[1]) / f"{name}{seed}.json").read_text())
                for name in old
            }
        for mode in ("before", "mass", "extent", "selective"):
            new = old if mode == "before" else apply(old, data[seed], mode)
            print(seed, mode, describe(pooled(new)))
            for n in new:
                if new[n] != old[n] or mode == "before":
                    print(
                        n,
                        sum(new[n][k] != row for k, row in old[n].items()),
                        describe(new[n]),
                    )
    if len(sys.argv) > 1:
        with lzma.open(path, "wt") as f:
            json.dump(data, f, allow_nan=False)

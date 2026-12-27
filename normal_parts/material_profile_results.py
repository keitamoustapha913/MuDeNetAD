"""Audit conditional material estimates using only predicted sizes for selection."""

import json
import lzma
import sys
from pathlib import Path

from .material_profile import choose, limits_from
from .mobile_copy_results import describe, pooled, previous, read, replay, validate


def baseline(seed):
    return replay(previous(seed), read(Path("normal_parts_mobile_copy.xz"))[seed])


def compare(rows, data, tracks, mode="full"):
    if data.keys() != tracks.keys():
        raise ValueError("Different mobile patch collections")
    out = {n: d.copy() for n, d in rows.items()}
    for n, r in data.items():
        old = tracks[n]["images"]
        if rows[n].keys() != r["images"].keys() or rows[n].keys() != old.keys():
            raise ValueError("Different image set")
        limits = limits_from(r["cal"])
        for k, (truth, sim, stats, opts) in r["images"].items():
            validate(rows[n][k], truth)
            if truth != old[k][0]:
                raise ValueError("Different patch reference")
            patches = old[k][2]
            for pair in [*opts.values(), *patches.values()]:
                validate([truth, *pair], truth)
            key = choose(
                sim,
                stats,
                {name: v[1] for name, v in opts.items()},
                limits,
                rows[n][k][2],
                r["area"],
                {name: v[1] for name, v in patches.items()},
                mode,
            )
            if key == "clear":
                out[n][k] = [truth, 0, 0]
            elif key == "patch":
                out[n][k] = [truth, *patches["1.5_2"]]
            elif key is not None:
                out[n][k] = [truth, *opts[key]]
    return out


if __name__ == "__main__":
    path = Path("normal_parts_material_profile.xz")
    records = {} if len(sys.argv) > 1 else read(path)
    for seed in ("42", "7"):
        rows = baseline(seed)
        tracks = read(Path("normal_parts_track_residual.xz"))[seed]
        if len(sys.argv) > 1:
            records[seed] = {
                n: read(Path(sys.argv[1]) / f"{n}{seed}.xz") for n in tracks
            }
        for mode in (
            "before",
            "stat",
            "soft",
            "patch",
            "empty",
            "shrink",
            "extend",
            "clear",
            "retain",
            "full",
        ):
            out = compare(rows, records[seed], tracks, mode)
            print(
                seed, mode, describe(pooled(out)), {n: describe(out[n]) for n in tracks}
            )
    if len(sys.argv) > 1:
        with lzma.open(path, "wt") as f:
            json.dump(records, f, allow_nan=False)

"""Replay learned boundary occlusions and audit prior preservation."""

import json
import lzma
import sys
from pathlib import Path

from .band_intrusion import choose, limits_from
from .slot_trace_results import describe, pooled, previous, read, replay, validate


def baseline(seed):
    rows, eligible = previous(seed)
    return replay(rows, read(Path("normal_parts_slot_trace.xz"))[seed], eligible)


def compare(rows, data, profiles, mode="grow"):
    if data.keys() != profiles.keys():
        raise ValueError("Different material profile collections")
    out = {n: d.copy() for n, d in rows.items()}
    for n, r in data.items():
        if rows[n].keys() != r["images"].keys():
            raise ValueError("Different image set")
        limits = limits_from(r["cal"])
        for k, (truth, stats, opts) in r["images"].items():
            validate(rows[n][k], truth)
            for pair in opts.values():
                validate([truth, *pair], truth)
            key = choose(stats, limits, rows[n][k][2], profiles[n]["area"], mode)
            if key is not None:
                out[n][k] = [truth, *opts[key]]
    return out


if __name__ == "__main__":
    path = Path("normal_parts_band_intrusion.xz")
    records = {} if len(sys.argv) > 1 else read(path)
    for seed in ("42", "7"):
        rows = baseline(seed)
        profiles = read(Path("normal_parts_material_profile.xz"))[seed]
        if len(sys.argv) > 1:
            records[seed] = {
                n: read(Path(sys.argv[1]) / f"{n}{seed}.xz") for n in profiles
            }
        for mode in (
            "before",
            "unrestricted",
            "firm",
            "tight",
            "wide",
            "stable",
            "grow",
        ):
            out = compare(rows, records[seed], profiles, mode)
            print(
                seed,
                mode,
                describe(pooled(out)),
                {n: describe(out[n]) for n in profiles},
            )
            if mode == "grow":
                for n in profiles:
                    changed = [k for k, v in out[n].items() if v != rows[n][k]]

                    def dice(row):
                        t, h, p = row
                        return 2 * h / max(t + p, 1)

                    print(
                        len(changed),
                        [k for k in changed if dice(out[n][k]) < dice(rows[n][k])],
                    )
    if len(sys.argv) > 1:
        with lzma.open(path, "wt") as f:
            json.dump(records, f, allow_nan=False)

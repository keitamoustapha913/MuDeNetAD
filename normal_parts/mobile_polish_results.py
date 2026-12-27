"""Reconstruct the source of each warning from the archived decisions."""

import json
import lzma
import sys
from pathlib import Path

from . import mobile_copy_results as copies
from . import mobile_fragment_results as fragments
from . import mobile_residue_results as residues
from .mobile_polish import choose
from .outline_repair_results import baseline, compare, describe, pooled, read, validate


def previous(seed):
    return compare(baseline(seed), read(Path("normal_parts_outline_repair.xz"))[seed])


def routes(seed, rows):
    """Trace newly selected proposals by their changes to predicted area alone."""
    data = read(Path("normal_parts_mobile_residue.xz"))[seed]
    routes = {n: {} for n in data}
    for module, archive, name in (
        (residues, "mobile_residue", "net"),
        (copies, "mobile_copy", "copy"),
        (fragments, "mobile_fragment", "fragment"),
    ):
        before = module.previous(seed)
        records = read(Path(f"normal_parts_{archive}.xz"))[seed]
        after = module.replay(before, records, "full")
        for n, sources in routes.items():
            for k, (_, _, area) in after[n].items():
                if area and area != before[n][k][2] and area == rows[n][k][2]:
                    if name == "copy" and records[n]["images"][k][2]["1"][1][1] != area:
                        continue
                    if (
                        name == "fragment"
                        and records[n]["images"][k][2]["broad_pad"][1] != area
                    ):
                        continue
                    sources[k] = name
    return routes


def replay(rows, data, selected, mode="full"):
    if data.keys() != selected.keys():
        raise ValueError("Different mobile collections")
    out = {n: d.copy() for n, d in rows.items()}
    for n, images in data.items():
        if images.keys() != selected[n].keys():
            raise ValueError("Different proposal set")
        for k, (truth, source, opts) in images.items():
            if source != selected[n][k] or set(opts) != {
                "before",
                "inside",
                "protected",
                "colour",
                "trim",
                "neural",
            }:
                raise ValueError("Different source or missing option")
            if rows[n][k] != [truth, *opts["before"]]:
                raise ValueError("Original warning mismatch")
            for pair in opts.values():
                validate([truth, *pair], truth)
            key = choose({name: v[1] for name, v in opts.items()}, source, mode)
            out[n][k] = [truth, *opts[key]]
    return out


if __name__ == "__main__":
    path = Path("normal_parts_mobile_polish.xz")
    records = {} if len(sys.argv) > 1 else read(path)
    for seed in ("42", "7"):
        rows = previous(seed)
        selected = routes(seed, rows)
        if len(sys.argv) > 1:
            records[seed] = {
                n: read(Path(sys.argv[1]) / f"{n}{seed}.xz") for n in selected
            }
        for mode in (
            "before",
            "neural",
            "trim",
            "colour",
            "protected",
            "conservative",
            "geometry",
            "restore",
            "full",
        ):
            out = replay(rows, records[seed], selected, mode)
            print(
                seed,
                mode,
                describe(pooled(out)),
                {n: describe(out[n]) for n in selected},
            )
            if mode == "full":
                print(
                    [
                        (k, v)
                        for n in selected
                        for k, v in out[n].items()
                        if v != rows[n][k]
                    ]
                )
    if len(sys.argv) > 1:
        with lzma.open(path, "wt") as f:
            json.dump(records, f, allow_nan=False)

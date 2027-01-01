"""Recount how patch-origin predictions change whole-region alarms."""

import base64
import gzip
import json
from pathlib import Path

from .shared_live_report import load, metrics, report


def read(seed):
    base, _ = load(seed)
    cases = {}
    for line in gzip.decompress(
        base64.b64decode(Path(f"shared_origin_{seed}.txt").read_bytes())
    ).splitlines():
        p, s, rows = json.loads(line)
        if p in cases or s != seed or p not in base:
            raise ValueError("Invalid collection")
        cases[p] = rows
        if rows is None:
            continue
        if rows.keys() != base[p].keys():
            raise ValueError("Missing photos")
        for key, (n, opts) in rows.items():
            if [n, *opts.get("base", [0, 0])] != base[p][key] or any(
                not 0 <= h <= min(n, a) or not a for h, a in opts.values()
            ):
                raise ValueError("Inconsistent counts")
    if cases.keys() != base.keys():
        raise ValueError("Missing collection")
    return base, cases


def replay(base, cases, name, mode):
    out = {p: r.copy() for p, r in base.items()}
    for p, rows in cases.items():
        if rows is None:
            continue
        for k, (n, opts) in rows.items():
            if name in opts and (
                mode == "first"
                or mode == "empty"
                and "base" not in opts
                or mode == "trim"
                and "base" in opts
                and opts[name][1] < opts["base"][1]
            ):
                out[p][k] = [n, *opts[name]]
    return out


if __name__ == "__main__":
    for seed in (42, 7):
        d = read(seed)
        for name in (
            "mean",
            "area",
            "whole",
            "relative",
            "fixed",
            "alien",
            "mix_relative",
            "mix_fixed",
        ):
            for mode in ("first", "empty", "trim"):
                stats = report(replay(*d, name, mode))
                print(seed, name, mode, metrics(stats["products"]["breakfast_box"]))
        for name in ("safe", "hue", "range", "typical", "range_fill", "typical_fill"):
            stats = report(replay(*d, name, "first"))
            print(
                seed,
                name,
                metrics(stats["products"]["breakfast_box"]),
                metrics(stats["all"]),
            )

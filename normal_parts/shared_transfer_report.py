"""Measure region restoration, inferred exchange extent and visible support."""

import base64
import gzip
import json
from pathlib import Path

import numpy as np

from .shared_live_report import metrics, report
from .shared_repair_report import read as repair


def read(seed):
    base, p, rows = repair(seed)
    q, s, pairs, limits, fields = json.loads(
        gzip.decompress(
            base64.b64decode(Path(f"shared_transfer_{seed}.txt").read_bytes())
        )
    )
    if q != p or s != seed or fields.keys() != rows.keys():
        raise ValueError("Missing transfer data")
    for k, (v, masks, visible) in fields.items():
        if len(v) != len(pairs) or any(
            n != rows[k][0] or not 0 <= h <= min(n, a) for n, h, a in masks + visible
        ):
            raise ValueError("Inconsistent region areas")
    return base, p, rows, pairs, np.asarray(limits), fields


def replay(base, p, rows, pairs, limits, fields, mode, visible=False, kind="rough"):
    out = {name: r.copy() for name, r in base.items()}
    for k, (n, stats, opts) in rows.items():
        v, regions, shown = fields[k]
        if stats.get("ratio", 0) > 1 and np.median(stats[kind]) < 0.1:
            out[p][k] = [n, *opts[kind]]
            continue
        if "single" in stats and visible:
            i = stats["single"]
            if shown[i][2] > 0.5 * regions[i][2]:
                out[p][k] = shown[i]
        if "pair" not in opts or mode == "none":
            continue
        for j, (a, b) in enumerate(pairs):
            h, area = opts["pair"]
            if regions[a][2] + regions[b][2] != area:
                continue
            x, y, z = v[j]
            gate = {
                "net": z > 0,
                "both": min(x, y) > 0,
                "normal": min(np.array([x, y]) - limits[j, :2]) > 0,
                "moderate": min(x, y) > 0 and max(x, y) < 2 / 3,
                "half": min(x, y) > 0 and max(x, y) < 0.5,
                "off": False,
            }[mode]
            if gate:
                out[p][k] = [n, h, area]
            elif opts["prior"] == opts["pair"]:
                out[p][k] = [n, *opts["origin"]]
    return out


def selected(base, p, rows, pairs, limits, fields):
    from .shared_transfer import choose

    out = {name: r.copy() for name, r in base.items()}
    for k, (n, stats, opts) in rows.items():
        v, regions, shown = fields[k]
        area = opts["prior"][1]
        if not area:
            continue
        index = None
        if "pair" in opts:
            matches = [
                j
                for j, (a, b) in enumerate(pairs)
                if regions[a][2] + regions[b][2] == opts["pair"][1]
            ]
            if len(matches) != 1:
                raise ValueError("Ambiguous pair")
            index = matches[0]
        name, j = choose(
            stats, area, v, index, [m[2] for m in regions], [m[2] for m in shown]
        )
        if name == "missing":
            out[p][k] = [n, regions[j][1] - shown[j][1], regions[j][2] - shown[j][2]]
        elif name != "origin" or opts["prior"] == opts["pair"]:
            out[p][k] = [n, *opts[name]]
    return out


if __name__ == "__main__":
    for s in (42, 7):
        d = read(s)
        for mode in ("none", "off", "net", "both", "normal", "moderate", "half"):
            for visible in (False, True):
                r = report(replay(*d, mode, visible))
                print(s, mode, visible, metrics(r["products"][d[1]]))

        chosen = report(selected(*d))
        print(
            s,
            "selected",
            chosen["passed"],
            metrics(chosen["products"][d[1]]),
            metrics(chosen["all"]),
        )

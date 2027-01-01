"""Recount missing-part warnings with identical physical support in every comparison."""

import json
import sys
from pathlib import Path

from normal_parts.live_evaluate import report


def load(path):
    return list(map(json.loads, Path(path).read_text().splitlines()))


def baseline(lines):
    out = {}
    for line in lines:
        product, key, n, *_ = line.split()
        group = out.setdefault(product, {})
        if key in group:
            raise ValueError("Repeated photo")
        group[key] = int(n)
    return out


def measurement(table, area, keys):
    if not keys <= table.keys() or area <= 0:
        raise ValueError("Unexpected warning")
    values = {}
    for k, (n, h) in table.items():
        if not 0 <= h <= min(n, area):
            raise ValueError("Invalid intersection")
        values[k] = [n, h, area] if k in keys else [n, 0, 0]
    scores = report({"collection": values})["all"]
    return [
        [
            v["pooled"],
            v["mean"],
            v["overlap"],
            v["healthy_alarms"],
            v["predicted_pixels"],
        ]
        for v in scores.values()
    ]


def trials(data, footprints, ref):
    if len(data) != len(ref) or {p for p, _, _ in data} != ref.keys():
        raise ValueError("Missing or repeated product")
    qualifying = {p for p, _, row in data if row is not None}
    lookup = {p: (n, x) for p, n, x in footprints}
    if len(lookup) != len(footprints) or qualifying != lookup.keys():
        raise ValueError("Different discovery")
    for p, n, row in data:
        if row is None:
            continue
        k, r, _, size, methods = row
        m, (count, scale, area, table) = lookup[p]
        if (n, k, r, size) != (m, count, scale, len(table)) or {
            k: v[0] for k, v in table.items()
        } != ref[p]:
            raise ValueError("Different fit or annotations")
        if set(methods) != {"rank", "42_0", "42_1", "7_0", "7_1"}:
            raise ValueError("Missing model")
        for _, short, extra in methods.values():
            for keys in (short, extra):
                if len(keys) != len(set(keys)) or not set(keys) <= table.keys():
                    raise ValueError("Invalid alerts")
        yield p, methods, table, area


if __name__ == "__main__":
    ref = baseline(Path("paired_fresh_42.txt").read_text().splitlines())
    for p, methods, table, area in trials(load(sys.argv[1]), load(sys.argv[2]), ref):
        rank = set(methods["rank"][1])
        for method, (_, missing, extra) in methods.items():
            direct = set(missing)
            for label, keys in (
                ("direct", direct),
                ("confirm", rank & direct),
                ("surplus", set(extra)),
            ):
                print(
                    json.dumps(
                        [p, method, label, len(keys), measurement(table, area, keys)],
                        allow_nan=False,
                    )
                )

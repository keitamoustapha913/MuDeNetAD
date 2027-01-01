"""Recount replacement and recovery policies from independent predictions."""

import base64
import gzip
import json
from pathlib import Path

from normal_parts.shared_local_flow_report import metrics, report, selected
from normal_parts.shared_local_flow_report import read as flow


def read(seed):
    base = selected(*flow(seed))
    records = {}
    for part in ("bag", "other"):
        for line in gzip.decompress(
            base64.b64decode(Path(f"moving_damage_{part}.txt").read_bytes())
        ).splitlines():
            p, r = json.loads(line)
            if p not in base or p in records:
                raise ValueError("Invalid collection")
            records[p] = None
            if r is None:
                continue
            limit, rows = r[str(seed)]
            if rows.keys() != base[p].keys():
                raise ValueError("Incomplete photos")
            for k, (_, _, *opts) in rows.items():
                if len(opts) != 3 or any(
                    n != base[p][k][0] or not 0 <= h <= min(n, a) for n, h, a in opts
                ):
                    raise ValueError("Inconsistent counts")
            records[p] = (limit, rows)
    if records.keys() != base.keys():
        raise ValueError("Missing collection")
    return base, records


def replay(base, records, column, mode):
    result = {p: r.copy() for p, r in base.items()}
    for p, r in records.items():
        if r is None:
            continue
        limit, rows = r
        for k, (v, i, *opts) in rows.items():
            prior = base[p][k][2]
            if v > limit and (
                mode == "all"
                or mode == "empty"
                and not prior
                or mode == "occupied"
                and prior
            ):
                result[p][k] = opts[column]
    return result


def corrected(seed, base, records, count, width):
    from moving_damage import decision

    _, flows = flow(seed)
    result = {p: r.copy() for p, r in base.items()}
    for p, r in records.items():
        if r is None:
            continue
        limit, rows = r
        for k, (v, i, *opts) in rows.items():
            n, _, a = base[p][k]
            f = flows[p][k][1]
            choice = decision(v, i, count, limit, a, width, f.get("02", [0, 0])[1])
            if choice == "damage":
                result[p][k] = opts[1] if a > count * width**2 else opts[2]
            elif choice == "flow":
                result[p][k] = [n, *f["05"]]
    return result


if __name__ == "__main__":
    for s in (42, 7):
        b, c = read(s)
        p = "screw_bag"
        limit, rows = c[p]
        print(s, "limit", limit)
        for k, (v, i, *opts) in rows.items():
            if b[p][k][2] > 80000 and (k.startswith("str") or v > limit):
                print(k, v, i, opts)
        for mode in ("empty", "occupied", "all"):
            for j in range(3):
                r = report(replay(b, c, j, mode))
                print(s, mode, j, metrics(r["products"][p]))

        # Archived mobile fit learned four proposals and a 69-pixel crop.
        result = report(corrected(s, b, c, 4, 69))
        print(s, "selected", metrics(result["products"][p]), metrics(result["all"]))

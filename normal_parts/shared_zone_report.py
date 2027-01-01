"""Audit stand-alone and additional zone warnings across all five products."""

import json
import lzma
from pathlib import Path

from .shared_density_report import check
from .shared_stripe_report import metrics, report
from .shared_stripe_report import selected as previous


def data(seed, grid=False):
    base = previous(seed)
    records = {}
    prefix = "shared_zone_grid" if grid else "shared_zone"
    for line in lzma.decompress(Path(f"{prefix}_{seed}.xz").read_bytes()).splitlines():
        p, s, rows = json.loads(line)
        if p in records or s != seed or p not in base:
            raise ValueError("Unexpected product or seed")
        check(base[p], rows)
        records[p] = rows
    if base.keys() != records.keys():
        raise ValueError("Missing product")
    return base, records


def apply(base, records, key, standalone=False, margin=1):
    out = {}
    for p, rows in records.items():
        updated = out[p] = {}
        for k, (n, opts) in rows.items():
            prior = [n, 0, 0] if standalone else base[p][k]
            if not prior[2] and key in opts and opts[key][0] > margin:
                updated[k] = [n, *opts[key][1:]]
            else:
                updated[k] = prior
    return out


def selected(seed):
    return apply(*data(seed), "site", margin=3)


if __name__ == "__main__":
    for seed in (42, 7):
        for grid in (False, True):
            b, r = data(seed, grid)
            for key, margin, alone in [
                ("prior", 1, False),
                ("local_0.35", 1, True),
                ("local_0.35", 1, False),
                ("site", 2, False),
                ("site", 3, False),
                ("site", 4, False),
            ]:
                d = apply(b, r, key, alone, margin)
                result = report(d)
                print(
                    seed,
                    "grid" if grid else "learned",
                    key,
                    margin,
                    alone,
                    metrics(result["all"]),
                    result["passed"],
                )
                if key == "site" and margin == 3:
                    for p, rows in d.items():
                        print(
                            p,
                            metrics(result["products"][p]),
                            [(k, v[1:]) for k, v in rows.items() if b[p][k] != v],
                        )

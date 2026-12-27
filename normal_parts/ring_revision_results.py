"""Compare unconditional replacement and area guards with or without routing."""

import json
import sys
from pathlib import Path

from .ring_exchange_results import describe, fill_silent, pooled, prior, read
from .ring_revision import revise
from .verified_pair_results import validate


def evaluate(rows, data, routes, only_material, factor):
    updated = {n: r.copy() for n, r in rows.items()}
    for n, r in rows.items():
        fill_silent(r, data[n], "24min")
        if only_material and routes[n] != "material":
            continue
        for k, (truth, opts) in data[n]["images"].items():
            if "24min" in opts and revise(r[k][2], opts["24min"][1], factor):
                updated[n][k] = [truth, *opts["24min"]]
                validate(updated[n][k], truth)
    return updated


if __name__ == "__main__":
    source = json.loads(Path("normal_parts_body_refit_results.json").read_text())
    routes = {n: r["route"] for n, r in source["42"].items()}
    assert all(
        routes == {n: r["route"] for n, r in rec.items()} for rec in source.values()
    )
    data = read(Path("normal_parts_ring_exchange.json.xz"))
    rows = prior(1042)
    for only_material in (False, True):
        for factor in (0, 1, 2, 3, 4):
            new = evaluate(rows, data, routes, only_material, factor)
            changes = [
                (n, k, v)
                for n, r in new.items()
                for k, v in r.items()
                if v != rows[n][k]
            ]
            print(
                only_material,
                factor,
                len(changes),
                describe(pooled(new)),
                changes if len(changes) < 4 else "",
            )
    for name, route in routes.items():
        if route == "material":
            other = (
                json.loads(Path(sys.argv[1]).read_text())
                if len(sys.argv) > 1
                else read(Path("normal_parts_ring_revision.json.xz"))
            )
            for group in (1042, 42):
                old = rows if group == 1042 else prior(group)
                for record in [data[name], other]:
                    new = evaluate(old, {**data, name: record}, routes, True, 2)
                    print(
                        group,
                        describe(pooled(new)),
                        describe(new[name]),
                        [(k, v) for k, v in new[name].items() if v != old[name][k]],
                    )

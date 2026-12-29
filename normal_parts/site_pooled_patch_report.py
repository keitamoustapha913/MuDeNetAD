"""Read the transfer probe's stdout and audit all healthy and structural photos."""

import json
import sys
from pathlib import Path

import numpy as np

from .site_inventory_audit import SOURCES, load


def collect(lines):
    records = {}
    for line in lines:
        if not line.startswith("counts "):
            continue
        _, product, group, stem, values = line.split(maxsplit=4)
        key = (product, f"{group}/{stem}")
        rows = np.asarray(json.loads(values))
        if key in records or rows.shape != (3, 6) or rows.dtype.kind != "i":
            raise ValueError(f"Invalid record {key}")
        alarm, hit, both, p, a, i = rows.T
        if (
            np.any(rows < 0)
            or np.any(i > np.minimum(p, a))
            or np.any(alarm != (p > 0))
            or np.any(hit > 1)
            or np.any(both != alarm * hit)
            or np.any(both > i)
        ):
            raise ValueError(f"Inconsistent pixel counts {key}")
        records[key] = rows
    return records


def summarize(rows):
    alarm, _, both, p, a, i = rows.T
    bad = a > 0
    return {
        "healthy_alarms": int(alarm[~bad].sum()),
        "peak_hits": int(both.sum()),
        "overlap": int((i > 0).sum()),
        "pooled": round(200 * i.sum() / (p + a).sum(), 3),
        "mean": round((200 * i[bad] / (p + a)[bad]).mean(), 3),
    }


def report(records):
    directory = Path(__file__).resolve().parents[1]
    expected = set()
    for product, file in SOURCES.items():
        inventory = load(directory / file)
        for key, (area, _, _) in inventory[42].items():
            if key.startswith("logical_anomalies/"):
                continue
            expected.add((product, key))
            if (product, key) not in records or np.any(
                records[product, key][:, 4] != area
            ):
                raise ValueError(
                    f"Missing photo or incorrect annotation area {product} {key}"
                )
        for column, seed in enumerate((42, 7), 1):
            recovered = [
                key
                for key, (a, i, _) in inventory[seed].items()
                if key.startswith("structural_anomalies/")
                and a
                and not i
                and records[product, key][column, 5]
            ]
            print(product, seed, "overlap on prior misses", recovered)
    if records.keys() != expected:
        raise ValueError("Unexpected photos")
    for product in [*SOURCES, "all"]:
        data = np.stack(
            [r for (name, _), r in records.items() if product in (name, "all")]
        )
        for column, method in enumerate(("direct", "net42", "net7")):
            print(product, method, json.dumps(summarize(data[:, column])))


if __name__ == "__main__":
    report(collect(sys.stdin))

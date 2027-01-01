"""Score fresh five-product predictions independently of previous experiment counts."""

import base64
import gzip
import json
from pathlib import Path

from .live_evaluate import report


def load(seed, control=False):
    collections = {}
    routes = {}
    for part in ("motion", "other"):
        path = Path(f"shared_live_{part}_{seed}.txt")
        for line in gzip.decompress(base64.b64decode(path.read_bytes())).splitlines():
            p, s, route, rows = json.loads(line)
            if p in collections or seed != s or not rows:
                raise ValueError("Invalid collection")
            routes[p] = route
            collections[p] = {}
            for k, values in rows.items():
                if len(values) not in (3, 5) or (
                    len(values) == 5 and route != "motion"
                ):
                    raise ValueError("Invalid control")
                collections[p][k] = [values[0], *values[-2:]] if control else values[:3]
    if len(collections) != 5 or sum(map(len, collections.values())) != 1568:
        raise ValueError("Incomplete coverage")
    return collections, routes


def audit(seed, collections, routes):
    from moving_roles_report import data
    from moving_roles_report import merge as mobile_merge

    from .shared_span_report import merge, read

    previous = merge(*read(seed), "hidden")
    mobile = mobile_merge(*data(seed), seed, "calibrated", "exclusive")
    if previous.keys() != collections.keys():
        raise ValueError("Different products")
    for p, r in collections.items():
        if r.keys() != previous[p].keys() or any(
            v[0] != previous[p][k][0] for k, v in r.items()
        ):
            raise ValueError("Different annotations")
        reference = mobile[p] if routes[p] == "mobile" else previous[p]
        if routes[p] != "motion" and reference != r:
            raise ValueError(f"Different previous results on {p}")


def metrics(row):
    summary = []
    for group in ("logical_anomalies", "structural_anomalies", "combined"):
        record = row[group]
        summary.extend(
            [round(record["pooled"], 3), round(record["mean"], 3), record["overlap"]]
        )
    return [*summary, row["combined"]["healthy_alarms"]]


if __name__ == "__main__":
    for seed in (42, 7):
        selected, routes = load(seed)
        stats = report(selected)
        print(seed, stats["passed"], metrics(stats["all"]))
        control = report(load(seed, True)[0])
        for p, row in stats["products"].items():
            print(p, routes[p], metrics(row))
            if routes[p] == "motion":
                print("without conflict alarm", metrics(control["products"][p]))
        audit(seed, selected, routes)

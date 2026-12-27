"""Audit all photos and combine surfaces with the prior inventory without reading overlap."""

from .extent_mass_results import read
from .five_product_audit import COUNTS, audit
from .logical_scan_results import summarize
from .partial_joint import audit as inventory


def merge(first, second):
    if first.keys() != second.keys():
        raise ValueError("Different photo sets")
    result = {}
    for key, row in first.items():
        other = second[key]
        if row[0] != other[0]:
            raise ValueError("Different annotation counts")
        result[key] = row if row[2] else other
    return result


def compare(data):
    if data.keys() != COUNTS.keys():
        raise ValueError("Incomplete product sets")
    for method in ("mean", "42", "7"):
        for level in ("max", "p95", "local", "scales", "joint"):
            rows = {n: d["rows"][method + level] for n, d in data.items()}
            for product, group, metrics in audit(rows):
                if group == "structural_anomalies":
                    yield method + level, product, metrics


def combined(data):
    for seed, hide, method, prior in inventory():
        if hide != "False" or method != "average":
            continue
        for key in [
            prefix + mode
            for prefix in ("mean", seed)
            for mode in ("max", "p95", "local", "scales", "joint")
        ]:
            new = data["screw_bag"]["rows"][key]
            yield seed, key, "fill", merge(prior, new)
            yield seed, key, "surface", merge(new, prior)


def records():
    data = read("rare_patch")
    extended = read("rare_local")
    if extended.keys() != data.keys():
        raise ValueError("Missing categories")
    for name in data:
        rows = data[name]["rows"]
        rows.update(extended[name]["rows"])
        source = rows["meanmax"]
        for view in rows.values():
            if view.keys() != source.keys() or any(
                v[0] != source[k][0] for k, v in view.items()
            ):
                raise ValueError("Different test populations")
    return data


if __name__ == "__main__":
    data = records()
    for method, name, (d, m, miss, alarms, _) in compare(data):
        print(method, name, round(d, 2), round(m, 2), miss, alarms)
    for seed, key, rule, rows in combined(data):
        z = summarize(rows)
        print(
            seed,
            key,
            rule,
            *[
                round(z[k]["dice"], 2)
                for k in ("logical_anomalies", "structural_anomalies", "combined")
            ],
            z["structural_anomalies"]["misses"],
            z["clean"],
        )

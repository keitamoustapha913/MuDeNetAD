"""Audit alarms and paired localization with fixed neural proposals."""

import json
from pathlib import Path
from statistics import mean

from .five_product_audit import COUNTS


def summarize(data):
    if data.keys() != COUNTS.keys():
        raise ValueError("Incomplete products")
    modes = next(iter(data.values())).keys()
    for name, d in data.items():
        if d.keys() != modes:
            raise ValueError("Missing comparison")
        for record in d.values():
            for s in ("42", "7"):
                if (
                    record[s]["metrics"]["logical_anomalies"]["defects"]
                    != COUNTS[name][1]
                    or record[s]["metrics"]["structural_anomalies"]["defects"]
                    != COUNTS[name][2]
                ):
                    raise ValueError("Missing defects")
                if record[s]["proposal"] != d["raw"][s]["proposal"]:
                    raise ValueError("Outline changed")
                if record[s]["metrics"]["clean"] != record["42"]["metrics"]["clean"]:
                    raise ValueError("Alarm depends on decoder")
    for mode in modes:
        entries = [d[mode] for d in data.values()]
        yield (
            mode,
            mean(v["42"]["auc"] for v in entries),
            sum(v["42"]["metrics"]["clean"] for v in entries),
            *[
                mean(v[s]["metrics"]["logical_anomalies"]["mean"] for v in entries)
                for s in ("42", "7")
            ],
        )


if __name__ == "__main__":
    data = json.loads(Path("normal_parts_bag_shift_full.json").read_text())
    for method, auc, alarms, a, b in summarize(data):
        print(method, f"{auc:.2f}", alarms, f"{a:.2f}", f"{b:.2f}")
        for name, d in data.items():
            r = d[method]
            print(
                name,
                r["42"]["metrics"]["clean"],
                f"{r['42']['auc']:.2f}",
                f"{r['42']['metrics']['logical_anomalies']['mean']:.2f}",
                *[round(v, 5) for v in r["validation"] + r["good"]],
            )

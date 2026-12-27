"""Summarize detection and localization separately for the matching experiment."""

import json
from pathlib import Path
from statistics import mean

from .five_product_audit import COUNTS


def summarize(data):
    if data.keys() != COUNTS.keys():
        raise ValueError("Missing products")
    keys = next(iter(data.values())).keys()
    for n, d in data.items():
        if d.keys() != keys or any(
            v["metrics"]["logical_anomalies"]["defects"] != COUNTS[n][1]
            for v in d.values()
        ):
            raise ValueError("Incomplete experiment")
    for key in keys:
        values = [d[key] for d in data.values()]
        yield (
            key,
            mean(v.get("energy_auc", float("nan")) for v in values),
            mean(v["auc"] for v in values),
            sum(v["pointing"] for v in values),
            mean(v["proposal"] for v in values),
            mean(v["metrics"]["logical_anomalies"]["mean"] for v in values),
            sum(v["metrics"]["clean"] for v in values),
        )


if __name__ == "__main__":
    print(
        "Method | mean cost AUROC | image AUROC | hits | proposal Dice | calibrated Dice | false alarms"
    )
    for run in ("flow", "gate"):
        for method, total, peak, hits, proposal, dice, alarms in summarize(
            json.loads(Path(f"normal_parts_bag_{run}.json").read_text())
        ):
            print(
                f"{method:18} {total:6.2f} {peak:6.2f} {hits} {proposal:.2f} {dice:.2f} {alarms}".replace(
                    "nan", "  -"
                )
            )

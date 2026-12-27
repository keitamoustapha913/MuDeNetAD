"""Summarize graph tests without giving a larger category more weight."""

import json
from pathlib import Path
from statistics import mean

from .five_product_audit import COUNTS


def summarize(rows):
    if set(rows) != set(COUNTS):
        raise ValueError("Incomplete product comparison")
    methods = next(iter(rows.values())).keys()
    for product, record in rows.items():
        if record.keys() != methods:
            raise ValueError("Missing method")
        for entry in record.values():
            for i, group in enumerate(("logical_anomalies", "structural_anomalies"), 1):
                if entry["metrics"][group]["defects"] != COUNTS[product][i]:
                    raise ValueError("Incomplete defect counts")
    for method in methods:
        v = [r[method] for r in rows.values()]
        yield (
            method,
            mean(e["mse"] for e in v),
            sum(e["pointing"] for e in v),
            mean(e["auc"] for e in v),
            mean(e["proposal"] for e in v),
            mean(e["metrics"]["logical_anomalies"]["mean"] for e in v),
            sum(e["metrics"]["clean"] for e in v),
        )


if __name__ == "__main__":
    for method, mse, hits, auc, proposal, dice, alarms in summarize(
        json.loads(Path("normal_parts_link_graph_results.json").read_text())
    ):
        print(
            f"{method:16} {mse:.3f} {hits} {auc:.2f} {proposal:.2f} {dice:.2f} {alarms}"
        )

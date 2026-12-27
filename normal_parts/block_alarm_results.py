"""Recount alarm comparisons and verify that only the admission rule changed."""

from .bag_flow_results import summarize
from .extent_mass_results import read
from .five_product_audit import COUNTS


def verify(data, prior):
    controls = {
        "position42",
        "position7",
        "all42",
        "all7",
        "tile",
        "learned",
        "transfer42",
    }
    methods = controls | {"transfer7", "without42", "without7"}
    rules = ("inventory", "peak", "area", "mean")
    if data.keys() != COUNTS.keys():
        raise ValueError("Missing product")
    for n, rows in data.items():
        if rows.keys() != {m + "_" + r for m in methods for r in rules}:
            raise ValueError("Incomplete comparison")
        for m in methods:
            base = rows[m + "_inventory"]
            if (
                m in controls
                and base != prior[n]["transfer" if m == "transfer42" else m]
            ):
                raise ValueError(f"{n} {m} changed predictions")
            for r in rules:
                row = rows[m + "_" + r]
                if (
                    row["proposal"] != base["proposal"]
                    or row["pointing"] != base["pointing"]
                ):
                    raise ValueError("Alarm changed outline")
                if row["metrics"]["structural_anomalies"]["defects"] != COUNTS[n][2]:
                    raise ValueError("Missing physical defects")
    return list(summarize(data))


if __name__ == "__main__":
    data = read("block_alarm")
    print("method, AUROC, point hits, mean Dice, false alarms, logical misses,", *data)
    for k, _, auc, hits, _, mean, alarms in verify(data, read("block_predict")):
        groups = [d[k]["metrics"]["logical_anomalies"] for d in data.values()]
        print(
            k,
            round(auc, 2),
            hits,
            round(mean, 2),
            alarms,
            sum(g["misses"] for g in groups),
            *[round(g["mean"], 2) for g in groups],
        )

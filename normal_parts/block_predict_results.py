"""Audit the fixed image alarm and summarize logical localization by product."""

from .bag_flow_results import summarize
from .block_predict_check import MODES
from .extent_mass_results import read
from .five_product_audit import COUNTS


def verify(data, previous):
    expected = {mode + s for mode in MODES for s in ("42", "7")} | {
        "transfer",
        "tile",
        "position",
        "random",
        "learned",
    }
    if data.keys() != COUNTS.keys():
        raise ValueError("Missing product")
    for n, rows in data.items():
        if rows.keys() != expected:
            raise ValueError("Incomplete comparison")
        ref = previous[n]["fixed42"]
        for d in rows.values():
            if (
                d["auc"] != ref["auc"]
                or d["metrics"]["clean"] != ref["metrics"]["clean"]
            ):
                raise ValueError("Image alarm changed")
            if d["metrics"]["structural_anomalies"]["defects"] != COUNTS[n][2]:
                raise ValueError("Structural sample count changed")
    return list(summarize(data))


if __name__ == "__main__":
    previous = read("bag_repair_exact")
    for name in ("block_predict", "block_split"):
        data = read(name)
        print(name, "hits proposal mean alarms", *data)
        for key, _, _, hits, proposal, mean, alarms in verify(data, previous):
            values = [
                d[key]["metrics"]["logical_anomalies"]["mean"] for d in data.values()
            ]
            print(
                key,
                hits,
                round(proposal, 2),
                round(mean, 2),
                alarms,
                *[round(x, 2) for x in values],
            )

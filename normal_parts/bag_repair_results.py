"""Recount replacement experiments and check the fixed-cost control."""

import json
import lzma
from pathlib import Path

import numpy as np

from .bag_flow_results import summarize
from .bag_repair_check import MODES
from .five_product_audit import COUNTS


def audit(rows, reference):
    methods = {k + s for k in MODES for s in ("42", "7")} | {
        "transfer",
        "fixed",
        "assigned",
        "gain",
    }
    for n, d in rows.items():
        if set(d) != methods:
            raise ValueError("Incomplete comparison")
        control = reference[n]["center"]
        for s in ("42", "7"):
            if d["fixed" + s] != control[s]:
                raise ValueError(f"{n} changed fixed control at {s}")
        for r in d.values():
            if (
                r["metrics"]["clean"] != control["42"]["metrics"]["clean"]
                or r["auc"] != control["42"]["auc"]
            ):
                raise ValueError("Alarm changed")
            if r["metrics"]["structural_anomalies"]["defects"] != COUNTS[n][2]:
                raise ValueError("Structural set changed")
    return list(summarize(rows))


if __name__ == "__main__":
    with lzma.open("normal_parts_bag_repair_exact.xz", "rt") as f:
        rows = json.load(f)
    reference = json.loads(Path("normal_parts_bag_shift_full.json").read_text())
    for name, _, auc, hits, proposal, dice, alarms in audit(rows, reference):
        print(f"{name:15} {hits} {proposal:.2f} {dice:.2f} {alarms}")
    probe = json.loads(Path("normal_parts_bag_repair_probe.json").read_text())
    for movement in ("stationary", "moved"):
        print(movement, np.sum([p[movement] for p in probe.values()], axis=0).round(2))
    with lzma.open("normal_parts_bag_mosaic.xz", "rt") as f:
        mosaic = json.load(f)
    print("Local reference comparison")
    for name, _, auc, hits, proposal, dice, alarms in summarize(mosaic):
        print(f"{name:15} {hits} {proposal:.2f} {dice:.2f} {alarms}")

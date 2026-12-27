"""Measure the contribution of one-to-one inventory matching across products."""

import json
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from .bag_flow import Inventory
from .distant_prediction import calibrate
from .distant_prediction_results import measure
from .five_product_audit import COUNTS
from .link_check import collect, score_maps
from .set_context_check import auc


def check(root):
    train, query, n, paths, shape = collect(root)
    fields = {}
    total = {}
    for name, cost in Inventory.fit(train).evaluate(query).items():
        raw = torch.from_numpy(np.sqrt(cost)[..., None])
        fields[name] = calibrate(raw[:n], raw[n:])
        energy = cost[n:].mean((1, 2))
        groups = np.array([p.parent.name for p in paths])
        total[name] = 100 * auc(
            energy[groups == "good"], energy[groups == "logical_anomalies"]
        )
    records = score_maps(root, paths, shape, fields)
    return {k: dict(measure(records, k), energy_auc=total[k]) for k in fields}


if __name__ == "__main__":
    torch.set_num_threads(1)
    cv.setNumThreads(1)
    roots = sorted(map(Path, sys.argv[1:]))
    if sorted(r.name for r in roots) != sorted(COUNTS):
        raise ValueError("Expected all five datasets")
    result = {}
    for root in roots:
        result[root.name] = check(root)
        print(
            root.name,
            [
                (k, round(v["energy_auc"], 2), v["pointing"])
                for k, v in result[root.name].items()
                if k.endswith("in") or k == "fixed"
            ],
            flush=True,
        )
    Path("normal_parts_bag_flow.json").write_text(json.dumps(result, allow_nan=False))

"""Compare binary and adaptively selected agreement on real logical defects."""

import json
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask
from normal_parts.live_evaluate import score
from normal_parts.logical_scan_check import count
from set_dependence import fit
from set_localization import conflicts, observations, project, rule
from set_variants import mismatch, select


def check(root):
    data, query, points, paths, nval, shape, r = observations(root)
    results = {}
    for seed in (42, 7):
        out = {}
        for name, cols in [("full", slice(None)), ("core", slice(32))]:
            x = data[:, :, cols]
            valid = query[:nval, :, cols]
            test = query[nval:, :, cols]
            inventory = fit(x, seed)
            settings = rule(inventory(x), inventory(valid))
            settings["match"] = False
            flags = conflicts(inventory(test), settings)
            chosen, models, summary = select(x, valid, seed)
            variants = {
                "inventory": flags,
                "binary": flags.copy(),
                "selected": flags.copy(),
            }
            for method, k in [("binary", 2), ("selected", chosen)]:
                if (
                    k is not None
                    and not summary[k]["valid_conflicts"]
                    and np.count_nonzero(summary[k]["sizes"]) > 1
                ):
                    variants[method] |= mismatch(models[k](test))
            evaluation = {}
            for method, alerts in variants.items():
                rows = {}
                for path, xy, flag in zip(
                    paths[nval:], points[nval:], alerts, strict=True
                ):
                    mask = project(shape, xy, flag, r)
                    group = path.parent.name
                    truth = (
                        load_mask(root, group, path, shape)
                        if group != "good"
                        else np.zeros(shape, bool)
                    )
                    rows[group + "/" + path.stem] = count(mask, truth)
                evaluation[method] = score(rows, "logical_anomalies")
            out[name] = {
                "selected": chosen,
                "counts": settings["count"],
                "fits": summary,
                "results": evaluation,
            }
        results[seed] = out
    return results


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    for root in map(Path, sys.argv[1:]):
        print(json.dumps([root.name, check(root)], allow_nan=False), flush=True)

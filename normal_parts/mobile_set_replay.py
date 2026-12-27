"""Reconstruct the live mobile rule from independently fitted component archives."""

import json
import lzma

import numpy as np

from .extent_mass_results import read
from .material_repeat import PARTNERS
from .partial_joint import apply, paired
from .peak_set import qualifies


def reconstruct():
    dense = read("extent_dense")
    rounds = read("peak_set_full")
    materials = read("extent_mass")
    repeats = read("material_repeat")
    fragments = read("partial_parts")
    arcs = read("partial_arc")
    results = {name: {} for name in dense}
    # The fragment and repeated-material archives each cover one population.
    eligible = [name for name, d in dense.items() if len(d["sizes"]) == 2]
    if len(eligible) != 1:
        raise ValueError("Refit fragments for each paired population")
    name = eligible[0]
    info, compact = rounds[name]
    for s in ("42", "7"):
        if not qualifies(info, s) or info["presence" + s] < 0.95:
            continue
        model = fragments[s + "False"]
        damage = arcs[s + "False"]
        limit = max(v[-1][0] for v in model["validation"])
        gate = max(damage["validation"])
        run = dense[name][s]
        weak = min(v[0][1] for v in run["validation"])
        mat = materials[name][s]
        val, amount = paired(mat, repeats[PARTNERS[s]])
        rows = {}
        for key, prior in run["methods"]["dense"].items():
            box = compact[key][1]["bounds" + s]
            region = mat["details"][key][1]
            absent = run["details"][key][0][1] < weak and amount[key] < min(val)
            raw = region if absent else (box if box[2] else prior)
            severity, _, (disk, _) = damage["test"][key]
            checked = apply(
                raw,
                region,
                absent,
                box[2] > 0,
                np.asarray(model["test"][key]),
                model["expected"],
                limit,
                severity,
                gate,
                disk,
            )
            rows[key] = [raw, checked]
        results[name][s] = rows
    return results


if __name__ == "__main__":
    data = reconstruct()
    with lzma.open("normal_parts_mobile_set.xz", "wt") as f:
        json.dump(data, f, allow_nan=False)

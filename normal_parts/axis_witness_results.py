"""Audit which length warnings are changed by an independent check."""

import json
from pathlib import Path

import numpy as np

from .axis_review import decision
from .logical_scan_results import summarize
from .patch_balance_results import read
from .repair_audit import change
from .verified_pair_results import validate


def replay(old, evidence, fragments):
    expected = evidence["expected"]
    tol = evidence["tolerance"]
    if (
        len(expected) != 2
        or not 0 < expected[0] < expected[1]
        or not 0 < 2 * tol < expected[1] - expected[0]
    ):
        raise ValueError("Unresolved normal lengths")
    if old.keys() != fragments.keys():
        raise ValueError("Different image set")
    variants = {
        m: old.copy()
        for m in ("texture_veto", "overshoot_veto", "fragment", "short_pair", "review")
    }
    for k, data in evidence["changes"].items():
        t, h, p = old[k]
        for name in ("ranked", "fixed", "adjusted"):
            validate(data[name], t)
        shared = data["shared"]
        ranked = data["ranked"][2]
        if not 0 < shared <= min(p, ranked) or shared > min(h, data["ranked"][1]) + min(
            p - h, ranked - data["ranked"][1]
        ):
            raise ValueError("Impossible intersection")
        if 3 * shared < p + ranked:
            continue
        scores = np.array(data["features"])
        if scores.shape != (2, 5) or not np.isfinite(scores).all():
            raise ValueError("Missing axis measurements")
        if scores.sum(1).prod() < 0:
            variants["texture_veto"][k] = [t, 0, 0]
        action = decision(data["sizes"], expected, tol, ranked, data["adjusted"][2])
        if action == "fragment":
            variants["overshoot_veto"][k] = [t, 0, 0]
            count, masks = fragments[k]
            if count != t:
                raise ValueError("Different annotation")
            if "train_peak_1" in masks:
                proposal = [t, *masks["train_peak_1"]]
                validate(proposal, t)
                variants["fragment"][k] = variants["review"][k] = proposal
        elif action == "adjusted":
            variants["short_pair"][k] = variants["review"][k] = data["adjusted"]
    return variants


def evaluate(root):
    base = read(root / "normal_parts_trim_live.json.xz")
    evidence = read(root / "normal_parts_axis_witness.json.xz")
    fragments = read(root / "normal_parts_fragment_search_results.json.xz")
    if (
        set(base) != {"42", "7"}
        or not evidence.keys() == base.keys() == fragments.keys()
    ):
        raise ValueError("Unpaired fits")
    result = {}
    for seed, record in base.items():
        old = record["images"]
        result[seed] = {}
        for mode, rows in replay(
            old, evidence[seed], fragments[seed]["images"]
        ).items():
            result[seed][mode] = {
                "metrics": summarize(rows),
                "effect": change(old, rows),
                "changes": {k: r for k, r in rows.items() if old[k] != r},
            }
    extras = read(root / "normal_parts_fragment_search_extra.json.xz")
    if set(extras) != {"13", "99"}:
        raise ValueError("Missing fragment checks")
    for seed, record in base.items():
        old = record["images"]
        for start, other in extras.items():
            rows = replay(old, evidence[seed], other["images"])["review"]
            result[seed]["fragment_" + start] = {
                "metrics": summarize(rows),
                "changes": {k: r for k, r in rows.items() if old[k] != r},
            }
    return result


if __name__ == "__main__":
    print(json.dumps(evaluate(Path(".")), allow_nan=False))

"""Reconcile local edge experiments against both full opening fits."""

import json
from pathlib import Path

from .logical_scan_results import summarize
from .patch_balance_results import read
from .repair_audit import change
from .verified_pair_results import validate


def subset(smaller, larger):
    if not 0 <= larger[1] - smaller[1] <= larger[2] - smaller[2]:
        raise ValueError("Inconsistent edge growth")


def replay(old, prior, edges, closed):
    if not old.keys() == prior.keys() == edges.keys() == closed.keys():
        raise ValueError("Unpaired images")
    modes = {
        f"{kind}_{w}": old.copy()
        for kind in ("grow", "both", "shrink", "closed", "confirmed")
        for w in (3, 7, 14)
        if (kind, w) != ("confirmed", 14)
    }
    for k, row in old.items():
        validate(prior[k], row[0])
        if prior[k][2] and prior[k] != row:
            raise ValueError("Earlier nonempty mask changed")
        if not prior[k][2]:
            if edges[k] or closed[k]:
                raise ValueError("Unexpected empty-mask edits")
            continue
        if set(closed[k]) != {
            "closed_3",
            "closed_7",
            "closed_14",
            "confirmed_3",
            "confirmed_7",
        }:
            raise ValueError("Missing growth check")
        for mode, proposal in (edges[k] | closed[k]).items():
            validate(proposal, row[0])
            modes[mode][k] = proposal
        for w in (3, 7, 14):
            shrink, both, grow, sealed = (
                modes[f"{kind}_{w}"][k] for kind in ("shrink", "both", "grow", "closed")
            )
            subset(shrink, row)
            subset(row, sealed)
            subset(sealed, grow)
            if any(row[i] + both[i] != shrink[i] + grow[i] for i in (1, 2)):
                raise ValueError("Inconsistent union counts")
            if w != 14:
                confirmed = modes[f"confirmed_{w}"][k]
                subset(row, confirmed)
                subset(confirmed, sealed)
                subset(confirmed, modes["closed_14"][k])
    return modes


def evaluate(root):
    data = [
        read(root / f"normal_parts_{name}.json.xz")
        for name in (
            "opening_live",
            "spatial_tip_live",
            "outline_edges",
            "bounded_growth",
        )
    ]
    if any(set(d) != {"42", "7"} for d in data):
        raise ValueError("Missing paired starts")
    result = {}
    for s, record in data[0].items():
        old = record["images"]
        modes = replay(old, data[1][s]["images"], data[2][s], data[3][s])
        result[s] = {
            m: {"scores": summarize(r), "effect": change(old, r)}
            for m, r in modes.items()
        }
    return result


if __name__ == "__main__":
    print(json.dumps(evaluate(Path(".")), allow_nan=False))

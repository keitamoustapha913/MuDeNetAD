"""Check the learned selection of individual GrabCut additions."""

import json
from pathlib import Path

from .logical_scan_results import summarize
from .outline_edge_results import subset
from .patch_balance_results import read
from .repair_audit import change
from .verified_pair_results import validate


def replay(old, prior, edges, record, *, trim=False):
    fits = record["images"]
    if not old.keys() == prior.keys() == edges.keys() == fits.keys():
        raise ValueError("Unpaired quality predictions")
    modes = {f"{w}_{q}": old.copy() for w in (3, 7, 14) for q in (0.9, 0.75, 0.5)}
    for k, row in old.items():
        validate(prior[k], row[0])
        if not prior[k][2]:
            if fits[k]:
                raise ValueError("Changed silent photo")
            continue
        if prior[k] != row or fits[k].keys() != modes.keys():
            raise ValueError("Changed mask or missing settings")
        for width in (3, 7, 14):
            previous = row
            for q in (0.9, 0.75, 0.5):
                mode = f"{width}_{q}"
                proposal = fits[k][mode]
                validate(proposal, row[0])
                if trim:
                    subset(proposal, previous)
                else:
                    subset(previous, proposal)
                modes[mode][k] = proposal
                previous = proposal
            if trim:
                subset(edges[k].get(f"shrink_{width}", row), previous)
            else:
                subset(previous, edges[k].get(f"grow_{width}", row))
    return modes


def evaluate(root, *, trim=False):
    data = [
        read(root / f"normal_parts_{name}.json.xz")
        for name in (
            "opening_live",
            "spatial_tip_live",
            "outline_edges",
            "edge_trim" if trim else "edge_quality",
        )
    ]
    if any(set(d) != {"42", "7"} for d in data):
        raise ValueError("Missing paired starts")
    result = {}
    for seed, record in data[0].items():
        old = record["images"]
        modes = replay(
            old, data[1][seed]["images"], data[2][seed], data[3][seed], trim=trim
        )
        result[seed] = {
            m: {"scores": summarize(r), "effect": change(old, r)}
            for m, r in modes.items()
        }
    return result


if __name__ == "__main__":
    print(
        json.dumps(
            {
                mode: evaluate(Path("."), trim=mode == "trim")
                for mode in ("grow", "trim")
            },
            allow_nan=False,
        )
    )

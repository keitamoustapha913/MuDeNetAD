"""Audit predicted material outside normal component projections."""

import argparse
import json
from math import isfinite
from pathlib import Path

from .anchor_progress import compare
from .logical_scan_results import summarize
from .patch_mass_results import read, replay
from .verified_pair_results import validate

MODES = ("silent", "grow", "majority", "replace", "refine", "union")


def policies(p, q, i):
    return {
        "silent": not p,
        "grow": i > 0,
        "majority": i > 0 and 2 * i >= p,
        "replace": True,
        "refine": i > 0 and 2 * i >= q,
        "union": not p or i > 0,
    }


def combine(old, proposal, intersection):
    t, h, p = old
    validate(proposal, t)
    validate(intersection, t)
    _, a, q = proposal
    _, b, i = intersection
    if not max(0, h + a - t) <= b <= min(h, a) or i - b > min(p - h, q - a):
        raise ValueError("Invalid spatial intersection")
    return [t, h + a - b, p + q - i]


def evaluate(old, data):
    if old.keys() != data["images"].keys():
        raise ValueError("Unpaired image set")
    reports = {}
    for name, limit in data["limits"].items():
        if not isfinite(limit) or limit < 0:
            raise ValueError("Invalid validation limit")
        rows = {m: old.copy() for m in MODES}
        for key, options in data["images"].items():
            mass, proposal, shared = options[name]
            union = combine(old[key], proposal, shared)
            if not isfinite(mass) or mass < 0:
                raise ValueError("Invalid regional score")
            if mass <= limit:
                continue
            for mode, accepted in policies(old[key][2], proposal[2], shared[2]).items():
                if accepted:
                    rows[mode][key] = (
                        proposal if mode in ("replace", "refine") else union
                    )
        reports[name] = rows
    return reports


def baseline(root):
    base, _ = compare(root)
    patches = read(root / "normal_parts_patch_mass.json.xz")
    return {
        s: replay(record["images"], patches[s])["mass"] for s, record in base.items()
    }


def progress(root, *, turn=False):
    data = read(
        root
        / (
            "normal_parts_turn_support.json.xz"
            if turn
            else "normal_parts_substance.json.xz"
        )
    )
    base = baseline(root)
    if base.keys() != data.keys():
        raise ValueError("Missing fit")
    return {
        s: {
            name: {mode: summarize(rows) for mode, rows in modes.items()}
            for name, modes in evaluate(old, data[s]).items()
        }
        for s, old in base.items()
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--turn", action="store_true")
    print(
        json.dumps(progress(Path("."), turn=parser.parse_args().turn), allow_nan=False)
    )

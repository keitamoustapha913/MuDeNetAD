"""Recount weak texture controls after brightness-conditioned color correction."""

import argparse
import json
import math
from pathlib import Path

from .component_context_check import expected
from .conditional_color_results import audit, choose
from .logical_scan_results import summarize


def select(rows, base, order, fallback=True):
    result = dict(base)
    for key, masks in rows.items():
        if fallback and base[key][2]:
            continue
        for method in order:
            if masks[method][2]:
                result[key] = masks[method]
                break
    return result


def verify(runs, root):
    color = json.loads(
        (root / "normal_parts_conditional_color_results.json").read_text()
    )
    prior = expected(root)
    if not runs or runs.keys() != color.keys():
        raise ValueError("Different products")
    reports = {}
    for product, pairs in runs.items():
        if pairs.keys() != prior[product].keys():
            raise ValueError("Different seeds")
        reports[product] = {}
        for seed, run in pairs.items():
            previous = prior[product][seed]
            correction = color[product][seed]
            audit(correction, previous)
            base = choose(correction["images"], previous)
            x, y, w, h = run["box"]
            if (
                min(x, y) < 0
                or min(w, h) <= 0
                or not 0 <= run["brightness"] <= 255
                or not all(
                    math.isfinite(run[m]) and run[m] > 0 for m in ("copy", "wave")
                )
            ):
                raise ValueError("Invalid normal calibration")
            rows = run["images"]
            if rows.keys() != base.keys():
                raise ValueError("Different image set")
            for key, masks in rows.items():
                if masks.keys() != {"copy", "wave"}:
                    raise ValueError("Missing controls")
                for counts in masks.values():
                    t, a, p = counts
                    if (
                        not all(type(v) is int for v in counts)
                        or t != base[key][0]
                        or not 0 <= a <= min(t, p)
                    ):
                        raise ValueError(f"Invalid counts for {key}")
            report = {"color": summarize(base)}
            for order in [("copy",), ("wave",), ("wave", "copy"), ("copy", "wave")]:
                for fallback in (True, False):
                    name = "_".join(order) + ("_fallback" if fallback else "_priority")
                    report[name] = summarize(select(rows, base, order, fallback))
            reports[product][seed] = report
    return reports


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--root", type=Path, default=Path("."))
    args = parser.parse_args()
    print(json.dumps(verify(json.loads(args.archive.read_text()), args.root), indent=2))

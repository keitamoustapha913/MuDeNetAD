"""Measure transfer from the repeated-object experiments to the mobile inventory."""

import json
from pathlib import Path

from .component_completion_results import corrected
from .logical_scan_results import summarize
from .patch_balance_results import read
from .repair_audit import change


def agreement(prior, detectors, tint, *, expand=True):
    # This screen uses image-level agreement. Check spatial overlap separately
    # before deploying a fused detector.
    result = prior.copy()
    for key, (truth, _, size) in prior.items():
        if not size:
            proposals = [d["images"][key][1].get("3_0") for d in detectors]
            votes = [pair for pair in proposals if pair]
            if len(votes) >= 2:
                result[key] = [truth, *votes[0]]
        elif expand:
            maps = tint["images"][key][1]
            sizes = [maps.get(f"{i}_0.5", [0, 0])[1] for i in range(3)]
            if min(sizes) > size:
                result[key] = [truth, *maps["1_0.5"]]
    return result


def evaluate(root):
    base = read(root / "normal_parts_fragment_search_live.json.xz")
    texture, slender, faint, tint = [
        read(root / f"normal_parts_bag_{name}.json.xz")
        for name in ("texture", "slender", "faint", "tint")
    ]
    if not base.keys() == texture.keys() == slender.keys() == faint.keys():
        raise ValueError("Unpaired insert fits")
    reports = {}
    for seed, record in base.items():
        prior = record["images"]
        entries = {"baseline": summarize(prior)}
        for name, source in (
            ("texture", texture[seed]),
            ("slender", slender[seed]),
            ("faint", faint[seed]),
            ("tint", tint),
        ):
            modes = (
                ("0_0.5", "1_0.5", "2_0.5", "2_0.5_local")
                if name == "tint"
                else ("3_0", "7_0", "11_0", "11_-2")
            )
            for mode in modes:
                replacement = corrected(prior, [(source, mode)])
                fallback = {k: v if v[2] else replacement[k] for k, v in prior.items()}
                entries[name + "_" + mode] = {
                    "replace": summarize(replacement),
                    "fallback": summarize(fallback),
                }
        detectors = (faint[seed], texture[seed], slender[seed])
        for option in (False, True):
            rows = agreement(prior, detectors, tint, expand=option)
            entries["agreement_and_color" if option else "agreement"] = {
                "scores": summarize(rows),
                "changes": change(prior, rows),
            }
        reports[seed] = entries
    return reports


if __name__ == "__main__":
    print(json.dumps(evaluate(Path(".")), allow_nan=False))

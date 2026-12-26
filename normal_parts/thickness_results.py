"""Measure how much of a gain depends on one photo or additional false alarms."""

import json
from pathlib import Path

from .component_completion_results import corrected
from .cut_progress import verified_rows
from .logical_scan_results import summarize
from .patch_balance_results import read
from .repair_audit import change


def evaluate(root):
    products, _, _ = verified_rows(root)
    width = read(root / "normal_parts_part_thickness.json.xz")
    paired = read(root / "normal_parts_paired_ends_results.json.xz")
    if paired.keys() != products.keys():
        raise ValueError("Unpaired end studies")
    report = {}
    for seed, rows in products.items():
        prior = rows["pushpins"]
        proposal = corrected(prior, [(width, "agreement_0.7")])
        entries = {
            "thickness": summarize(proposal),
            "changes": change(prior, proposal),
            "changed_images": sum(prior[k] != proposal[k] for k in prior),
        }
        for mode in ("core_1.0", "core_0.98", "core_0.9"):
            candidate = corrected(proposal, [(paired[seed], mode)])
            fallback = {k: v if v[2] else candidate[k] for k, v in proposal.items()}
            entries[mode] = summarize(fallback)
        report[seed] = entries
    return report


if __name__ == "__main__":
    print(json.dumps(evaluate(Path(".")), allow_nan=False))

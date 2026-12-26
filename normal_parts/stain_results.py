"""Audit synthetic stain localization and a whole-mask median with color evidence."""

import json
from pathlib import Path

from .abundance_results import replay
from .logical_scan_results import summarize
from .median_inspector import middle
from .patch_balance_results import read
from .region_repair_results import inspect
from .repair_audit import change


def combine(prior, stage, relative, mode, size):
    result = prior.copy()
    for key, (truth, options) in stage["images"].items():
        color = relative["images"][key][1].get(f"{size}_1_0.25")
        if mode not in options:
            continue
        if size is None:
            result[key] = [truth, *options[mode]]
        elif color:
            choices = [prior[key], [truth, *color], [truth, *options[mode]]]
            result[key] = choices[middle([v[2] for v in choices])]
    return result


def evaluate(root):
    relative = read(root / "normal_parts_relative_abundance.json.xz")
    stain = read(root / "normal_parts_stain_support.json.xz")
    base = read(root / "normal_parts_fragment_search_live.json.xz")
    if set(base) != {"42", "7"} or base.keys() != stain.keys():
        raise ValueError("Unpaired fits")
    reports = {}
    for seed, record in base.items():
        prior = replay(record["images"], relative)
        inspect(prior, stain[seed])
        report = {"before": summarize(prior)}
        for mode in ("3_0", "3_2", "7_0", "11_0"):
            for size in (None, 0, 1, 2):
                new = combine(prior, stain[seed], relative, mode, size)
                report[f"{mode}_{size}"] = summarize(new)
                if (mode, size) == ("3_2", 2):
                    report["effect"] = change(prior, new)
                    report["changes"] = {
                        k: [prior[k], v] for k, v in new.items() if prior[k] != v
                    }
        reports[seed] = report
    return reports


if __name__ == "__main__":
    print(json.dumps(evaluate(Path(".")), allow_nan=False))

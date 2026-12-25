"""Audit material proposals against earlier scans using whole-mask decisions."""

import argparse
import json
import math
from pathlib import Path

from .logical_scan_results import summarize


def audit(pair, prior, attachment, seed):
    if set(pair) != {"gray", "color"}:
        raise ValueError("Missing color control")
    base = {k: v["full"] for k, v in prior["images"].items()}
    if not base or base.keys() != attachment["images"].keys():
        raise ValueError("Mismatched attachment images")
    fallback = {
        k: v if v[2] else attachment["images"][k]["all"] for k, v in base.items()
    }
    reports = {"base": summarize(base), "attachment": summarize(fallback)}
    for name, run in pair.items():
        rows = run["images"]
        if run["seed"] != int(seed) or run["color"] is not (name == "color"):
            raise ValueError("Wrong training control")
        if not math.isfinite(run["limit"]) or run["limit"] < 0:
            raise ValueError("Invalid normal cutoff")
        if rows.keys() != base.keys():
            raise ValueError("Different image set")
        for key, counts in rows.items():
            t, h, p = counts
            if (
                not all(type(v) is int for v in counts)
                or t != base[key][0]
                or not 0 <= h <= min(t, p)
            ):
                raise ValueError(f"Invalid counts for {key}")
        for suffix, previous in [("", base), ("_after_attachment", fallback)]:
            reports[name + suffix] = summarize(
                {k: v if v[2] else rows[k] for k, v in previous.items()}
            )
        reports[name + "_first"] = summarize(
            {k: v if v[2] else base[k] for k, v in rows.items()}
        )
    return reports


def verify(runs, root):
    def load(name):
        return json.loads((root / f"normal_parts_{name}_results.json").read_text())

    prior = load("part_contrast")
    attachments = load("attachment_transfer")
    if not runs or runs.keys() != prior.keys():
        raise ValueError("Different products")
    reports = {}
    for product, pairs in runs.items():
        if pairs.keys() != prior[product].keys():
            raise ValueError("Different seeds")
        reports[product] = {
            seed: audit(pair, prior[product][seed], attachments[product][seed], seed)
            for seed, pair in pairs.items()
        }
    return reports


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--root", type=Path, default=Path("."))
    args = parser.parse_args()
    print(json.dumps(verify(json.loads(args.archive.read_text()), args.root), indent=2))

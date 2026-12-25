"""Audit deterministic outline fits against both prior neural seeds."""

import argparse
import json
import math
from pathlib import Path

from .attachment_transfer_results import verify as verify_attachments
from .logical_scan_results import summarize


def audit(ranks, prior, transfer):
    if set(ranks) != {"4", "6", "10"}:
        raise ValueError("Incomplete rank comparison")
    base = {k: v["full"] for k, v in prior["images"].items()}
    fallback = {k: v if v[2] else transfer["images"][k]["all"] for k, v in base.items()}
    reports = {"base": summarize(base), "attachment": summarize(fallback)}
    methods = {"depth", "texture"}
    for rank, run in ranks.items():
        rows = run["images"]
        if run["rank"] != int(rank) or run["limits"].keys() != methods:
            raise ValueError("Wrong outline controls")
        if not all(math.isfinite(v) and v >= 0 for v in run["limits"].values()):
            raise ValueError("Invalid normal cutoff")
        if rows.keys() != base.keys():
            raise ValueError("Different image set")
        for key, masks in rows.items():
            if masks.keys() != methods:
                raise ValueError("Missing mask")
            for counts in masks.values():
                t, h, p = counts
                if (
                    not all(type(v) is int for v in counts)
                    or t != base[key][0]
                    or not 0 <= h <= min(t, p)
                ):
                    raise ValueError(f"Invalid counts for {key}")
        for method in sorted(methods):
            for suffix, previous in [("", base), ("_with_attachment", fallback)]:
                reports[rank + "_" + method + suffix] = summarize(
                    {
                        k: rows[k][method] if rows[k][method][2] else v
                        for k, v in previous.items()
                    }
                )
    return reports


def verify(runs, root):
    def load(name):
        return json.loads((root / f"normal_parts_{name}_results.json").read_text())

    prior = load("part_contrast")
    attachments = load("attachment_transfer")
    verify_attachments(attachments, root)
    if not runs or runs.keys() != prior.keys():
        raise ValueError("Different products")
    return {
        product: {
            seed: audit(ranks, previous, attachments[product][seed])
            for seed, previous in prior[product].items()
        }
        for product, ranks in runs.items()
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--root", type=Path, default=Path("."))
    args = parser.parse_args()
    print(json.dumps(verify(json.loads(args.archive.read_text()), args.root), indent=2))

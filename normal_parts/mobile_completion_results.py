"""Require fresh predictions to match independently fitted component controls."""

import argparse
import json
from pathlib import Path

from .logical_scan_results import summarize
from .outline_distance_results import verify as verify_outlines


def audit(run, base, shape, attachment):
    if run["limits"] != shape["limits"] or run["limit"] != attachment["limit"]:
        raise ValueError("Calibration changed")
    if run["images"].keys() != base["images"].keys():
        raise ValueError("Different image set")
    for key, masks in run["images"].items():
        prior = base["images"][key]["full"]
        distance = shape["images"][key]["depth"]
        outline = distance if distance[2] else prior
        full = outline if outline[2] else attachment["images"][key]["all"]
        if masks != {"prior": prior, "outline": outline, "full": full}:
            raise ValueError(f"Different prediction counts at {key}")
    return {
        method: summarize({key: v[method] for key, v in run["images"].items()})
        for method in ("prior", "outline", "full")
    }


def verify(runs, root):
    def load(name):
        return json.loads((root / f"normal_parts_{name}_results.json").read_text())

    base = load("part_contrast")
    shapes = load("outline_distance")
    attachments = load("attachment_transfer")
    verify_outlines(shapes, root)
    if not runs or runs.keys() != base.keys():
        raise ValueError("Different products")
    reports = {}
    for product, pairs in runs.items():
        if pairs.keys() != base[product].keys():
            raise ValueError("Different seeds")
        reports[product] = {
            seed: audit(
                run,
                base[product][seed],
                shapes[product]["4"],
                attachments[product][seed],
            )
            for seed, run in pairs.items()
        }
    return reports


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--root", type=Path, default=Path("."))
    args = parser.parse_args()
    print(json.dumps(verify(json.loads(args.archive.read_text()), args.root), indent=2))

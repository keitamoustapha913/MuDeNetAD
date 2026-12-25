"""Audit spot proposal coverage and replay the directional fallback."""

import argparse
import json
from pathlib import Path

from . import growth_calibration_results as prior
from .logical_scan_results import summarize
from .verified_pair_results import validate

MODES = ("global", "within", "standard", "extended", "color", "strict", "trace")


def audit(rows, study):
    if rows.keys() != study["images"].keys():
        raise ValueError("Incomplete crease study")
    changes = {k: {} for k in MODES}
    for key, (t, masks, n, hits) in study["images"].items():
        validate(rows[key], t)
        if not 0 <= hits <= n or (not t and hits) or (not n and masks):
            raise ValueError("Invalid spot centers")
        if set(masks) - set(MODES) or (
            set(masks) & set(MODES[2:]) and not set(MODES[2:]) <= masks.keys()
        ):
            raise ValueError("Invalid crease controls")
        for mode, counts in masks.items():
            validate(counts, t)
            if not rows[key][2] and counts[2]:
                changes[mode][key] = counts
        if "trace" in masks:
            _, h, p = masks["trace"]
            _, a, b = masks["strict"]
            if not 0 <= h - a <= p - b:
                raise ValueError("Inconsistent neural thresholds")
    return {
        "prior": summarize(rows),
        **{
            mode: {"changes": diff, "metrics": summarize(rows | diff)}
            for mode, diff in changes.items()
        },
    }


def run(root, directory=None, *, return_rows=False):
    rows = prior.run(root, return_rows=True)
    spots = json.loads((root / "normal_parts_spot_context_results.json").read_text())
    archive = (
        {}
        if directory
        else json.loads((root / "normal_parts_crease_context_results.json").read_text())
    )
    controls = {}
    for name in spots:
        pairs = rows[name]
        empty = [
            key
            for key in pairs["42"]
            if key.startswith("structural_anomalies/")
            and all(not images[key][2] for images in pairs.values())
        ]
        controls[name] = {}
        for seed, images in pairs.items():
            if directory:
                archive.setdefault(name, {})[seed] = json.loads(
                    (directory / f"{name}_{seed}.json").read_text()
                )
            study = archive[name][seed]
            checks = audit(images, study)
            for key, entry in study["images"].items():
                if entry[0] != spots[name][seed]["images"][key][0]:
                    raise ValueError("Different spot annotation")
            checks["persistent_empty"] = {
                key: study["images"][key][2:] for key in empty
            }
            controls[name][seed] = checks
            images.update(checks["trace"]["changes"])
    if return_rows:
        return rows
    products = {
        name: {seed: summarize(images) for seed, images in pairs.items()}
        for name, pairs in rows.items()
    }
    return archive if directory else {"products": products, "controls": controls}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, nargs="?")
    args = parser.parse_args()
    print(
        json.dumps(
            run(Path("."), args.directory), allow_nan=False, separators=(",", ":")
        )
    )

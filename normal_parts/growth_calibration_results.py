"""Replay calibrated boundary growth on masks with archived network outputs."""

import argparse
import json
from pathlib import Path

from normal_parts.read_report import read_report

from . import join_extent_results
from .extent_audit import baseline
from .fragment_extent import LIMIT, enable_growth
from .fragment_extent_results import MODES
from .growth_calibration import threshold
from .logical_scan_results import summarize
from .verified_pair_results import validate


def replay(images, original, study, calibration, *, strict=True, **settings):
    changes = {}
    unavailable = []
    for key, before in images.items():
        if not 0 < before[2] <= LIMIT**2:
            continue
        if original[key] != before:
            if threshold(calibration, 40, **settings) is not None:
                if strict:
                    raise ValueError(f"Missing current proposal for {key}")
                unavailable.append(key)
            continue
        if key not in study["eligible"]:
            continue
        w, h, options = study["eligible"][key]
        if max(w, h) > LIMIT:
            continue
        level = threshold(calibration, max(40, 2 * max(w, h)), **settings)
        if level is None:
            continue
        hit, pred = options[MODES.index(f"jitter_grow{level}")]
        counts = [before[0], hit, pred]
        validate(counts, before[0])
        if not 0 <= hit - before[1] <= pred - before[2]:
            raise ValueError("Growth removed earlier pixels")
        if counts != before:
            changes[key] = counts
    return {
        "changes": changes,
        "unavailable": unavailable,
        "metrics": summarize(images | changes),
    }


def run(root, directory=None, *, return_rows=False):
    rows = join_extent_results.run(root, return_rows=True)
    old = baseline(root)
    extent = read_report(root / "normal_parts_fragment_extent_results.json.xz")
    if tuple(extent["modes"]) != MODES:
        raise ValueError("Unexpected proposal order")
    archive = (
        {}
        if directory
        else json.loads(
            (root / "normal_parts_growth_calibration_results.json").read_text()
        )
    )
    products = {}
    controls = {}
    for name, pairs in rows.items():
        products[name] = {}
        for seed, images in pairs.items():
            study = extent["studies"][name][seed]
            if not enable_growth(study["probe"]):
                if directory:
                    archive.setdefault(name, {})[seed] = json.loads(
                        (directory / f"{name}_{seed}.json").read_text()
                    )
                data = archive[name][seed]
                if set(data) != {"primary", "repeat"}:
                    raise ValueError("Expected two calibration samples")
                checks = {"prior": summarize(images)}
                for label, settings in [
                    ("agreement", {}),
                    ("primary", {}),
                    ("repeat", {}),
                    ("mean", {"upper": False}),
                    ("unscaled", {"scale": False}),
                ]:
                    cal = (
                        data
                        if label == "agreement"
                        else {
                            "sample": data["repeat" if label == "repeat" else "primary"]
                        }
                    )
                    checks[label] = replay(
                        images,
                        old[name][seed],
                        study,
                        cal,
                        strict=label == "primary",
                        **settings,
                    )
                controls.setdefault(name, {})[seed] = checks
                images.update(checks["primary"]["changes"])
            products[name][seed] = summarize(images)
    if return_rows:
        return rows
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

"""Replay shared neural center corrections alongside the local regression."""

import argparse
import json
from pathlib import Path

from . import contact_confidence_results as prior
from .logical_scan_results import summarize
from .verified_pair_results import validate


def audit(rows, study, original, seed):
    images = study["images"]
    if images.keys() != rows.keys() or original.keys() != rows.keys():
        raise ValueError("Different image sets")
    changes = {k: {} for k in ("original", "ridge", "shared", "held")}
    for key, (t, masks) in images.items():
        validate(rows[key], t)
        truth, _, fits = original[key]
        old = fits.get(seed, {})
        if (
            truth != t
            or masks.get("original") != old.get("original")
            or set(masks) - {"original", "shared", "held"}
        ):
            raise ValueError("Different original decision")
        options = dict(masks)
        if "refined" in old:
            options["ridge"] = old["refined"]
        for h, p in options.values():
            validate([t, h, p], t)
        for k, diff in changes.items():
            fallback = options.get("original", options.get(k))
            if fallback is not None and fallback[1] > rows[key][2]:
                diff[key] = [t, *fallback]
    return {
        k: {"changes": diff, "metrics": summarize(rows | diff)}
        for k, diff in changes.items()
    }


def run(root, directory=None):
    rows = prior.run(root, return_rows=True)
    reference = json.loads(
        (root / "normal_parts_landmark_offset_results.json").read_text()
    )
    if directory:
        archive = {
            s: json.loads((directory / f"{s}.json").read_text()) for s in ("42", "7")
        }
    else:
        archive = json.loads(
            (root / "normal_parts_shared_band_results.json").read_text()
        )
    if set(archive) != {"42", "7"}:
        raise ValueError("Incomplete transfer seeds")
    report = {}
    for seed, study in archive.items():
        target = study["target"]
        if target not in reference or sorted(study["sources"]) != sorted(
            rows.keys() - {target}
        ):
            raise ValueError("Inconsistent transfer products")
        report[seed] = audit(
            rows[target][seed], study, reference[target][seed]["images"], seed
        )
    return archive if directory else report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, nargs="?")
    args = parser.parse_args()
    print(
        json.dumps(
            run(Path("."), args.directory), allow_nan=False, separators=(",", ":")
        )
    )

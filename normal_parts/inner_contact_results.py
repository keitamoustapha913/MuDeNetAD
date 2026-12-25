"""Recount missing internal contacts and compare alternative localization rules."""

import argparse
import json
from pathlib import Path

from . import crease_context_results as prior
from .inner_contact import reliable
from .logical_scan_results import summarize
from .verified_pair_results import validate

PRIMARY = "expected_track"
CONTACT = {"own", "center", "partner", "expected", "partner_track", PRIMARY}
MODES = sorted(CONTACT | {"plain", "shuffled", "floor"})


def audit(rows, study):
    if rows.keys() != study["images"].keys():
        raise ValueError("Incomplete contact evaluation")
    if not reliable(study["models"]["contact"]["validation"]):
        raise ValueError("Contact did not pass normal validation")
    changes = {k: {} for k in MODES}
    for key, (t, masks) in study["images"].items():
        validate(rows[key], t)
        if CONTACT.intersection(masks) and not CONTACT.issubset(masks):
            raise ValueError("Incomplete contact controls")
        if "floor" in masks and masks["floor"] != masks.get(PRIMARY):
            raise ValueError("Unexpected validation floor proposal")
        for method, counts in masks.items():
            validate(counts, t)
            if method not in changes:
                raise ValueError("Unknown contact control")
            if method in ("expected", "partner"):
                _, h, p = counts
                _, a, b = masks[method + "_track"]
                if not 0 <= a - h <= b - p:
                    raise ValueError("Track removed earlier pixels")
            if not rows[key][2] and counts[2]:
                changes[method][key] = counts
    return {
        "prior": summarize(rows),
        "models": study["models"],
        **{
            k: {"changes": v, "metrics": summarize(rows | v)}
            for k, v in changes.items()
        },
    }


def run(root, directory=None, *, return_rows=False):
    rows = prior.run(root, return_rows=True)
    links = json.loads((root / "normal_parts_join_extent_results.json").read_text())
    archive = (
        {}
        if directory
        else json.loads((root / "normal_parts_inner_contact_results.json").read_text())
    )
    controls = {}
    for product in links:
        controls[product] = {}
        for seed, images in rows[product].items():
            if directory:
                archive.setdefault(product, {})[seed] = json.loads(
                    (directory / f"{product}_{seed}.json").read_text()
                )
            study = archive[product][seed]
            checks = audit(images, study)
            controls[product][seed] = checks
            images.update(checks[PRIMARY]["changes"])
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

"""Verify the independently refitted selector before replaying its mask choices."""

import argparse
import json
from pathlib import Path

from .logical_scan_results import summarize
from .patch_balance_results import compare, read
from .patch_choice import choose, nearby
from .patch_compatibility_results import references
from .verified_pair_results import validate


def audit(fit, record):
    if any(fit[k] != record[k] for k in ("limits", "reference")):
        raise ValueError("Different patch calibration")
    for t, h, p, a, b in fit["trials"]:
        validate([t, h, p], t)
        validate([t, a, b], t)
        if not t or not p or not 0 <= h - a <= p - b:
            raise ValueError("Invalid nested synthetic masks")
    return choose(fit["trials"])


def run(root, archive):
    base = references(root)
    balance = read(root / "normal_parts_patch_balance_results.json.xz")
    control = read(root / "normal_parts_patch_compatibility_results.json.xz")
    data = (
        {
            s: {
                p: json.loads((archive / f"{s}-{p}.json").read_text()) for p in products
            }
            for s, products in base.items()
        }
        if archive.is_dir()
        else read(archive)
    )
    if base.keys() != data.keys() or any(
        base[s].keys() != data[s].keys() for s in base
    ):
        raise ValueError("Incomplete fits")
    reports = {}
    for s, products in base.items():
        reports[s] = {}
        total = {}
        fixed = {}
        for p, prior in products.items():
            fit = data[s][p]
            mode = audit(fit, balance[s][p])
            options = compare(prior, control[s][p]["local"], balance[s][p])
            rows = prior.copy()
            for k, (_, maps) in balance[s][p]["images"].items():
                if prior[k][2] or "stable" not in maps:
                    continue
                chosen = nearby(
                    fit["trials"], maps["stable"][1], maps.get("core", (0, 0))[1]
                )
                rows[k] = options[chosen][k]
            fixed.update(
                {k.replace("/", f"/{p}/", 1): v for k, v in options[mode].items()}
            )
            reports[s][p] = {
                "mode": mode,
                "fixed": summarize(options[mode]),
                "detected_trials": len(fit["trials"]),
                **summarize(rows),
            }
            total.update({k.replace("/", f"/{p}/", 1): v for k, v in rows.items()})
        reports[s]["overall"] = dict(summarize(total), fixed=summarize(fixed))
    return data if archive.is_dir() else reports


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "archive",
        nargs="?",
        type=Path,
        default=Path("normal_parts_patch_choice_results.json.xz"),
    )
    print(
        json.dumps(
            run(Path("."), parser.parse_args().archive),
            allow_nan=False,
            separators=(",", ":"),
        )
    )

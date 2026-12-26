"""Reconcile integrated outline growth and trimming with isolated comparisons."""

import argparse
import json
from pathlib import Path

from .abundance_progress import verified_rows
from .finish_progress import progress as finish_progress
from .fragment_progress import summarize_products
from .gap_support_results import replay as trim
from .outline_consent_results import replay as extend
from .outline_edge_results import subset
from .patch_balance_results import read
from .repair_audit import change
from .verified_pair_results import validate


def compare(stage, base, old, expected, live):
    if stage not in ("grow", "trim") or live["route"] != "mobile":
        raise ValueError("Unexpected inspection method")
    new = live["images"]
    if not base.keys() == old.keys() == expected.keys() == new.keys():
        raise ValueError("Unpaired image coverage")
    interactions = {}
    changed = []
    for key, row in new.items():
        prior = old[key]
        validate(row, base[key][0])
        if bool(row[2]) != bool(prior[2]):
            raise ValueError("Outline refinement created or erased a warning")
        if stage == "grow":
            subset(prior, row)
        else:
            subset(row, prior)
        if prior == base[key]:
            if row != expected[key]:
                raise ValueError(f"Different integrated counts on {key}")
        elif row != prior or expected[key] != base[key]:
            interactions[key] = {
                "input": prior,
                "output": row,
                "isolated": expected[key],
            }
        if row != prior:
            changed.append(key)
    return {
        "changes": changed,
        "interactions": interactions,
        "effect": change(old, new),
    }


def progress(root, *, include_trim=False):
    finish_progress(root)
    products, _ = verified_rows(root)

    def archive(name):
        data = read(root / f"normal_parts_{name}.json.xz")
        if data.keys() != products.keys():
            raise ValueError("Different training starts")
        return data

    base = archive("trim_live")
    finish = archive("finish_live")
    growth = archive("outline_consent")
    live = archive("consent_live")
    material = archive("density_live")
    if include_trim:
        cuts = archive("gap_practice")
        final = archive("gap_live")
    checks = {}
    for seed, rows in products.items():
        original = base[seed]["images"]
        earlier = finish[seed]["images"]
        expected = extend(original, growth[seed])["rare_third"]
        checks[seed] = {
            "grow": compare("grow", original, earlier, expected, live[seed])
        }
        latest = live[seed]["images"]
        if include_trim:
            expected = trim(
                original, cuts[seed]["changes"], ("balanced", "retain95", "retain99")
            )["retain95_12"]
            checks[seed]["trim"] = compare(
                "trim", original, latest, expected, final[seed]
            )
            latest = final[seed]["images"]
        rows["breakfast_box"] = material[seed]["images"]
        rows["screw_bag"] = latest
    return summarize_products(products) | {"checks": checks}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trim", action="store_true")
    print(
        json.dumps(
            progress(Path("."), include_trim=parser.parse_args().trim), allow_nan=False
        )
    )

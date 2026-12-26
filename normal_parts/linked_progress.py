"""Check linked-count refits against prior pipelines and standalone inventory fits."""

import json
from pathlib import Path

from .linked_results import paired
from .patch_balance_results import read
from .region_repair_results import inspect
from .role_palette_results import counts


def verify(before, after, inventory):
    report = paired(before, after)
    for seed, changes in report["changes"].items():
        inspect(before[seed]["images"], inventory[seed])
        initial = counts(inventory[seed])
        for key in changes["changed"]:
            if after[seed]["images"][key] != initial[key]:
                raise ValueError(f"Unexplained changed counts on {seed}/{key}")
    return report


def evaluate(root):
    def archive(name):
        return read(root / f"normal_parts_{name}.json.xz")

    result = {}
    for group, seeds, prior, source in (
        ("main", ("42", "7"), "palette_live", "role_hard"),
        ("fresh", ("101", "202", "303"), "fresh_stable", "fresh_count"),
    ):
        old = archive(prior)
        new = archive("linked_" + group)
        if set(new) != set(seeds) or not new.keys() <= old.keys():
            raise ValueError("Missing or unexpected starts")
        result[group] = verify(
            {s: old[s] for s in seeds}, {s: new[s] for s in seeds}, archive(source)
        )
    return result


if __name__ == "__main__":
    print(json.dumps(evaluate(Path(".")), allow_nan=False))

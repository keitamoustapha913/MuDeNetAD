"""Audit the new deletion and mask measurements against the fixed linear control."""

import argparse
import json
import math
from pathlib import Path

from .shared_completion_results import measure
from .soft_layout import choose, confirmed
from .verified_pair_results import validate

METHODS = ("linear", "mass", "typical", "prior", "net", "held")


def audit(record, old):
    for group in ("val", "good"):
        row = record[group]
        errors = row["errors"]
        if (
            row["count"] != old[group]["count"]
            or set(errors) != set(METHODS)
            or not all(math.isfinite(x) and x >= 0 for x in errors.values())
            or errors["linear"] != old[group]["errors"]["linear"]
        ):
            raise ValueError("Invalid deletion study")
    if ("vacancy" in record) != ("vacancy" in old):
        raise ValueError("Changed eligibility")
    if "vacancy" not in record:
        return
    study = record["vacancy"]
    ref = old["vacancy"]
    limits = study["limits"]
    if (
        set(limits) != set(METHODS)
        or not all(0 <= x <= 1 for x in limits.values())
        or limits["linear"] != ref["limits"]["linear"]
        or study["images"].keys() != ref["images"].keys()
    ):
        raise ValueError("Invalid calibration or candidate set")
    for key, (t, masks) in study["images"].items():
        truth, prior = ref["images"][key]
        if (
            t != truth
            or set(masks) != set(METHODS)
            or masks["linear"] != prior["linear"]
        ):
            raise ValueError("Changed mask control")
        for h, p, v in masks.values():
            validate([t, h, p], t)
            if not 0 <= v <= 1:
                raise ValueError("Invalid presence score")


def confirmed_masks(report, choice):
    def select(masks):
        scores = {k: row[2] for k, row in masks.items()}
        return confirmed(choice, scores, report["limits"])

    return measure(report, choice, select=select)


def run(root, directory=None):
    old = json.loads((root / "normal_parts_shared_completion_results.json").read_text())
    data = (
        {s: json.loads((directory / f"{s}.json").read_text()) for s in old}
        if directory
        else json.loads((root / "normal_parts_soft_layout_results.json").read_text())
    )
    if data.keys() != old.keys() or any(
        v.keys() != old[s].keys() for s, v in data.items()
    ):
        raise ValueError("Incomplete coverage")
    result = {}
    for s, products in data.items():
        result[s] = {}
        for name, record in products.items():
            audit(record, old[s][name])
            choice = choose(record["val"]["errors"])
            out = {"choice": choice, "errors": record["good"]["errors"]}
            if "vacancy" in record:
                out["masks"] = {k: measure(record["vacancy"], k) for k in METHODS}
                out["confirmed"] = confirmed_masks(record["vacancy"], choice)
            result[s][name] = out
    return data if directory else result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, nargs="?")
    print(
        json.dumps(
            run(Path("."), parser.parse_args().directory),
            allow_nan=False,
            separators=(",", ":"),
        )
    )

"""Cross-check photo-based normal deletions and real vacancy controls."""

import json
import math
from pathlib import Path
from statistics import mean

from .shared_completion_results import measure

METHODS = ("held", "strongest", "mass", "calibrated_mass", "calibrated")


def audit(row, spread, old):
    if row["deletions"] != old["good"]["count"] or spread["count"] != row["deletions"]:
        raise ValueError("Deletion count mismatch")
    if row["gain"] != spread["gain"] or sum(spread["bootstrap"].values()) != 1000:
        raise ValueError("Invalid normal calibration")
    if set(row["rmse"]) != set(METHODS) or not all(
        math.isfinite(x) and x >= 0 for x in row["rmse"].values()
    ):
        raise ValueError("Invalid test errors")
    for name in ("held", "calibrated"):
        if not math.isclose(
            spread["errors"][name]["rmse"], row["rmse"][name], abs_tol=1e-6
        ):
            raise ValueError("Repeat mismatch")
    if ("vacancy" in old) != ("vacancy" in row):
        raise ValueError("Changed vacancy eligibility")
    for name in ("held", "strongest"):
        if row["rmse"][name] != old["good"]["errors"][name]:
            raise ValueError("Changed position control")
        if "vacancy" in row and row["vacancy"][name] != measure(old["vacancy"], name):
            raise ValueError("Changed vacancy control")


def verify(root):
    data = json.loads((root / "normal_parts_role_sharpness_results.json").read_text())
    old = json.loads((root / "normal_parts_role_choice_results.json").read_text())
    output = {}
    if data.keys() != old.keys():
        raise ValueError("Missing seed")
    for seed, ref in old.items():
        rows = data[seed]["positions"]
        stats = data[seed]["stability"]
        if not rows.keys() == stats.keys() == ref.keys():
            raise ValueError("Missing product")
        for product, row in rows.items():
            audit(row, stats[product], ref[product])
        output[seed] = {
            name: mean(row["rmse"][name] for row in rows.values()) for name in METHODS
        }
    return output


if __name__ == "__main__":
    print(json.dumps(verify(Path(".")), allow_nan=False, indent=2))

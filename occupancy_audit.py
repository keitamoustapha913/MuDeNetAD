"""Recompute zone localization scores from the nonempty predictions."""

import json
import math
import sys
from pathlib import Path

from dense_region_audit import audit
from moving_groups_audit import check


def verify(base, report):
    seeds = {"42", "7"}
    methods = {"mean", "single", "block"}
    if set(report["validation"]) != seeds or set(report["results"]) != seeds:
        raise ValueError("Incomplete seed comparison")
    for seed, rows in report["results"].items():
        validation = report["validation"][seed]
        if set(rows) != methods or set(validation) != methods:
            raise ValueError("Incomplete mask comparison")
        for errors in validation.values():
            if len(errors) != 2 or not all(
                math.isfinite(x) and 0 <= x <= 1 for x in errors
            ):
                raise ValueError("Invalid validation discrepancy")
        for row in rows.values():
            audit(base, row)
    return True


if __name__ == "__main__":
    print(json.dumps(check(*map(Path, sys.argv[1:]), verifier=verify)))

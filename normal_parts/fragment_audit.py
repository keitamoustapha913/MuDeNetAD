"""Measure sensitivity to fragment training and to the mix of test images."""

import json
from pathlib import Path

from .fragment_search_results import compare, run
from .logical_scan_results import summarize
from .paired_errors import compare as paired
from .patch_balance_results import read
from .repair_audit import change
from .spatial_intrusion_results import run as baseline


def audit(root):
    base = baseline(root, return_rows=True)
    records = read(root / "normal_parts_fragment_search_extra.json.xz")
    if set(records) != {"13", "99"}:
        raise ValueError("Missing independent fragment fit")
    old = read(root / "normal_parts_region_repair_live.json.xz")
    final = run(root, return_rows=True)
    results = {"shared": paired(final, "structural_anomalies")}
    for seed, rows in base.items():
        previous = old[seed]["screw_bag"]["images"]
        results[seed] = {"paired": change(previous, final[seed]), "controls": {}}
        for extra, stage in records.items():
            selected = compare(rows, stage)["selected"]
            results[seed]["controls"][extra] = summarize(selected)
    return results


if __name__ == "__main__":
    print(json.dumps(audit(Path(".")), allow_nan=False))

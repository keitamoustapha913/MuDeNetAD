"""Audit whether a disjoint texture warning replaced a correct inventory decision."""

import json
from pathlib import Path

from .local_trace_results import compare
from .median_inspector import audit
from .patch_balance_results import read
from .region_repair_results import inspect
from .role_palette_results import counts


def audit_stages(root):
    fits = read(root / "normal_parts_fresh_stable.json.xz")
    first = read(root / "normal_parts_fresh_count.json.xz")
    last = read(root / "normal_parts_fresh_texture.json.xz")
    if (
        set(fits) != {"101", "202", "303"}
        or fits.keys() != first.keys()
        or fits.keys() != last.keys()
    ):
        raise ValueError("Unpaired stages")
    results = {}
    for seed, record in fits.items():
        images = record["images"]
        for report in (first[seed], last[seed]):
            inspect(images, report)
        initial = counts(first[seed])
        results[seed] = {
            k: {
                "inventory": initial[k],
                "texture": last[seed]["images"][k][1].get("11_0"),
                "final": v,
            }
            for k, v in images.items()
            if k.startswith("logical_anomalies/") and initial[k] != v
        }
    return results


def paired(old, new):
    if old.keys() != new.keys():
        raise ValueError("Unpaired pipeline fits")
    return {
        "before": audit(old),
        "after": audit(new),
        "changes": {s: compare(v["images"], new[s]["images"]) for s, v in old.items()},
    }


if __name__ == "__main__":
    print(json.dumps(audit_stages(Path(".")), allow_nan=False))

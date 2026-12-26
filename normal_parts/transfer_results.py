"""Audit photometric transfer and normal patch density on the verified trim fits."""

import json
from pathlib import Path

from .contrast_results import replay
from .fragment_search_results import compare as variants
from .local_trace_results import compare
from .logical_scan_results import summarize
from .patch_balance_results import read
from .region_repair_results import inspect


def evaluate(root, trial):
    base = read(root / "normal_parts_trim_live.json.xz")
    records = read(root / f"normal_parts_{trial}.json.xz")
    if set(base) != {"42", "7"} or records.keys() != base.keys():
        raise ValueError("Unpaired runs")
    result = {}
    for seed, record in records.items():
        old = base[seed]["images"]
        inspect(old, record)
        if trial == "patch_density":
            keys = [f"{w}_{q}" for w in (1, 3, 7) for q in (0, 0.5, 1)]
        else:
            keys = [k for k in variants(old, record) if k.endswith("_1")]
        runs = result[seed] = {}
        for key in keys:
            for policy in ("fallback", "replace"):
                new = replay(old, record, key, fallback=policy == "fallback")
                runs[f"{key}_{policy}"] = {
                    "scores": summarize(new),
                    "changes": compare(old, new),
                }
    return result


if __name__ == "__main__":
    print(
        json.dumps(
            {
                trial: evaluate(Path("."), trial)
                for trial in ("shadow_rgb", "shadow_contrast", "patch_density")
            },
            allow_nan=False,
        )
    )

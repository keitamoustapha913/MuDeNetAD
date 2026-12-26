"""Pair color-only controls and local contrast channels on the same bag photos."""

import json
from pathlib import Path

from .local_trace_results import compare
from .logical_scan_results import summarize
from .patch_balance_results import read
from .region_repair_results import inspect
from .repair_audit import change


def replay(old, report, key, *, fallback):
    return {
        name: [t, *maps[key]]
        if key in maps and (not fallback or not old[name][2])
        else old[name]
        for name, (t, maps) in report["images"].items()
    }


def evaluate(root):
    base = read(root / "normal_parts_abundance_live.json.xz")
    results = {}
    for trial in ("rgb", "contrast"):
        archive = read(root / f"normal_parts_bag_{trial}.json.xz")
        if set(archive) != {"42", "7"} or archive.keys() != base.keys():
            raise ValueError("Unpaired fits")
        results[trial] = {}
        for seed, report in archive.items():
            prior = base[seed]["images"]
            inspect(prior, report)
            runs = {"baseline": summarize(prior)}
            for key in ("3_0", "7_0", "11_0"):
                for policy in ("fallback", "replace"):
                    new = replay(prior, report, key, fallback=policy == "fallback")
                    runs[f"{policy}_{key}"] = {
                        "scores": summarize(new),
                        "changes": compare(prior, new),
                        "structural": change(prior, new),
                    }
            results[trial][seed] = runs
    return results


if __name__ == "__main__":
    print(json.dumps(evaluate(Path(".")), allow_nan=False))

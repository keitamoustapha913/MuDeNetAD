"""Cross-check isolated inventory alarms against the first nested mask return."""

import json
import lzma
import sys
from pathlib import Path

from .stage_trace_results import SEEDS
from .substance_results import read


def audit(data, traces):
    if data.keys() != traces.keys():
        raise ValueError("Unpaired fits")
    for seed, record in data.items():
        seen = set()
        for key, events in traces[seed].items():
            name, row = events[0]
            if name != "DualInventory":
                continue
            alarm = record["images"].get(key)
            if (alarm is None and row[2]) or (alarm is not None and alarm[1] != row):
                raise ValueError(f"Different inventory mask counts on {seed}/{key}")
            seen.add(key)
        if not record["images"].keys() <= traces[seed].keys():
            raise ValueError("Unknown photos")
        print(seed, len(seen), "initial masks checked", record["expected"])
        for action in ("restore", "short", "surplus", "axis"):
            cases = [(k, v) for k, v in record["images"].items() if v[0] == action]
            for group in ("good", "structural_anomalies", "logical_anomalies"):
                rows = [v[1] for k, v in cases if k.startswith(group + "/")]
                print(
                    action,
                    group,
                    len(rows),
                    sum(h > 0 for _, h, _ in rows),
                    sum(h for _, h, _ in rows),
                    sum(p - h for _, h, p in rows),
                )


if __name__ == "__main__":
    path = Path("normal_parts_inventory_source.json.xz")
    if len(sys.argv) > 1:
        data = {s: read(Path(sys.argv[1]) / f"source_{s}.json.xz") for s in SEEDS}
    else:
        data = read(path)
    audit(data, read(Path("normal_parts_stage_trace.json.xz")))
    if len(sys.argv) > 1:
        with lzma.open(path, "xt") as f:
            json.dump(data, f)

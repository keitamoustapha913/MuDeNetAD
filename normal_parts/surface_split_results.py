"""Cross self-supervised incision models with both verified material fits."""

import math
from pathlib import Path

from .contrast_results import replay
from .independent_results import brief
from .region_repair_results import inspect
from .repair_audit import change
from .substance_results import read, summarize


def evaluate(old, record):
    inspect(old, record)
    limits = record["limits"]
    if not 0 <= limits["q97"] <= limits["max"] or not math.isfinite(limits["max"]):
        raise ValueError("Invalid normal mass limits")
    for _, maps in record["images"].values():
        if maps.keys() - {"max", "q97"}:
            raise ValueError("Unexpected proposals")
        a, b = maps.get("max", [0, 0])
        h, p = maps.get("q97", [0, 0])
        if not 0 <= h - a <= p - b:
            raise ValueError("Relaxed limit lost pixels")
    for mode in ("max", "q97"):
        rows = replay(old, record, mode, fallback=True)
        recovered = [k for k, (t, h, p) in rows.items() if old[k][1] == 0 < h]
        yield mode, rows, recovered


if __name__ == "__main__":
    baseline = read(Path("normal_parts_density_live.json.xz"))
    for s, record in baseline.items():
        old = record["images"]
        print("prior", s, brief(summarize(old)))
        for seed in (42, 7, 13):
            proposal = read(Path(f"normal_parts_surface_split_{seed}.json.xz"))
            for mode, rows, recovered in evaluate(old, proposal):
                print(
                    s,
                    seed,
                    mode,
                    brief(summarize(rows)),
                    recovered,
                    change(old, rows)["mean_change_points"],
                )

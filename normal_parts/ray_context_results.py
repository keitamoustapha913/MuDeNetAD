"""Replay a normal-only choice between relational and spatial masks."""

import argparse
import json
import math
from pathlib import Path

import numpy as np

from .logical_scan_results import summarize
from .ray_context import supported
from .verified_pair_results import validate


def replay(record, base):
    losses = record["brier"]
    log = record["losses"]
    counts = record["counts"]
    if (
        type(record["fixed"]) is not bool
        or len(counts) < 2
        or np.shape(log) != (2, len(counts))
        or not np.isfinite(log).all()
        or np.min(log) < 0
        or np.shape(losses) != (2, len(counts))
        or not np.isfinite(losses).all()
        or np.max(losses) > 1
        or np.min(losses) < 0
        or any(type(c) is not int or not 0 <= c <= base["count"] for c in counts)
    ):
        raise ValueError("Invalid normal evidence")
    old = base["evidence"]["learned"]
    target = record["target"]
    agreement = counts.count(target) / len(counts)
    if target != old["target"] or not math.isclose(agreement, old["agreement"]):
        raise ValueError("Role refit differs from archived results")
    spatial = record["images"]
    if not spatial.keys() <= base["images"].keys() or (spatial and not record["fixed"]):
        raise ValueError("Unexpected spatial predictions")
    use = supported(losses)
    use_log = supported(log)
    rows = {m: {} for m in ("rays", "spatial", "fixed_first", "log", "choice")}
    for k, (t, maps) in base["images"].items():
        ray = [t, *maps["learned"][1:]]
        vacancy = spatial.get(k, [t, 0, 0])
        validate(ray, t)
        validate(vacancy, t)
        rows["rays"][k] = ray
        rows["spatial"][k] = vacancy
        rows["log"][k] = ray if use_log else vacancy
        rows["fixed_first"][k] = vacancy if record["fixed"] else ray
        rows["choice"][k] = ray if use else vacancy
    gain = np.subtract(*losses)
    return {
        "log_supported": use_log,
        "method": "rays" if use else "spatial" if record["fixed"] else "abstain",
        "gain": float(gain.mean()),
        "se": float(gain.std(ddof=1) / np.sqrt(len(gain))),
        "scores": {m: summarize(r) for m, r in rows.items()},
    }


def run(root, archive):
    base = json.loads((root / "normal_parts_ray_inventory_results.json").read_text())
    data = (
        {s: json.loads((archive / f"{s}.json").read_text()) for s in base}
        if archive.is_dir()
        else json.loads(archive.read_text())
    )
    if data.keys() != base.keys() or any(
        data[s].keys() != b.keys() for s, b in base.items()
    ):
        raise ValueError("Incomplete evaluation")
    out = {s: {p: replay(data[s][p], r) for p, r in b.items()} for s, b in base.items()}
    return data if archive.is_dir() else out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "archive",
        nargs="?",
        type=Path,
        default=Path("normal_parts_ray_context_results.json"),
    )
    print(
        json.dumps(
            run(Path("."), parser.parse_args().archive),
            allow_nan=False,
            separators=(",", ":"),
        )
    )

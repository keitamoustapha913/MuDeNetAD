"""Audit separator calibration and fill only previously empty masks."""

import argparse
import json
from pathlib import Path

import numpy as np

from .landmark_contrast_results import metrics
from .peak_overflow_results import run as previous
from .verified_pair_results import validate

MODES = (
    "contrast",
    "learned",
    "shuffled",
    "negative",
    "confirmed",
    "shuffled_confirmed",
    "weak",
)
PARENTS = {
    "negative": ("learned",),
    "confirmed": ("negative", "weak"),
    "shuffled_confirmed": ("shuffled", "weak"),
}


def replay(record, prior, fixed):
    if set(record) != (set(MODES) if fixed else set()):
        raise ValueError("Missing separator control")
    rows = {"original": prior}
    active = {}
    for mode in MODES:
        item = record.get(mode, {"low": [], "high": [], "images": {}})
        lo, hi = np.asarray(item["low"]), np.asarray(item["high"])
        if (
            lo.ndim != 1
            or lo.shape != hi.shape
            or not np.isfinite([lo, hi]).all()
            or (fixed and not len(lo))
        ):
            raise ValueError("Invalid validation evidence")
        ids = set(np.flatnonzero(lo > hi))
        if mode == "weak":
            ids = set(range(len(lo)))
        active[mode] = len(ids)
        rows[mode] = prior.copy()
        for key, (t, h, p, flags) in item["images"].items():
            if key not in prior or not flags or not set(flags) <= ids or not p:
                raise ValueError("Unsupported separator")
            validate([t, h, p], prior[key][0])
            for parent in PARENTS.get(mode, ()):
                candidate = record[parent]["images"].get(key)
                if (
                    candidate is None
                    or not set(flags) <= set(candidate[3])
                    or h > candidate[1]
                    or p - h > candidate[2] - candidate[1]
                ):
                    raise ValueError("Confirmation expanded a mask")
            if not prior[key][2]:
                rows[mode][key] = [t, h, p]
    return active, rows


def run(root, archive):
    base = previous(
        root, root / "normal_parts_peak_overflow_results.json", return_rows=True
    )
    context = json.loads((root / "normal_parts_ray_context_results.json").read_text())
    data = (
        {s: json.loads((archive / f"{s}.json").read_text()) for s in base}
        if archive.is_dir()
        else json.loads(archive.read_text())
    )
    if data.keys() != base.keys() or any(
        data[s].keys() != b.keys() for s, b in base.items()
    ):
        raise ValueError("Incomplete evaluation")
    out = {}
    for s, products in base.items():
        out[s] = {}
        total = {}
        for p, prior in products.items():
            active, rows = replay(data[s][p], prior, context[s][p]["fixed"])
            out[s][p] = {
                "active": active,
                "metrics": {m: metrics(r) for m, r in rows.items()},
            }
            for mode, r in rows.items():
                total.setdefault(mode, {}).update({(p, k): v for k, v in r.items()})
        out[s]["overall"] = {m: metrics(r) for m, r in total.items()}
    return data if archive.is_dir() else out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "archive",
        nargs="?",
        type=Path,
        default=Path("normal_parts_neighbor_strip_results.json"),
    )
    print(
        json.dumps(
            run(Path("."), parser.parse_args().archive),
            allow_nan=False,
            separators=(",", ":"),
        )
    )

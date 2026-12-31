"""Audit the extent experiment against every archived prediction, including clean images."""

import argparse
import json
import lzma
from pathlib import Path

import numpy as np

from normal_parts.read_report import read_report

from .extent_audit import baseline
from .logical_scan_results import summarize
from .verified_pair_results import validate

MODES = tuple(
    f"{kind}_{name}"
    for kind in ("jitter", "fragment")
    for name in (
        "single",
        *(f"{op}{k}" for op in ("grow", "new") for k in range(-1, 4)),
    )
) + tuple(f"dilate{k}" for k in range(1, 5))


def compact(rows, record):
    if rows.keys() != record["images"].keys():
        raise ValueError("Incomplete extent evaluation")
    changes = {}
    for key, (old, w, h, measured) in record["images"].items():
        if old != rows[key]:
            raise ValueError(
                f"Different prior prediction on {key}: {old} vs {rows[key]}"
            )
        if not (0 <= old[2] <= w * h) or min(w, h) < 0 or (not old[2] and max(w, h)):
            raise ValueError("Invalid bounding box")
        if not old[2] or max(w, h) > 192:
            if measured:
                raise ValueError("Unexpected proposals on ineligible mask")
            continue
        if set(measured) != set(MODES):
            raise ValueError("Missing or unexpected control")
        for mode, counts in measured.items():
            validate(counts, old[0])
            if "_new" not in mode and (
                counts[1] < old[1] or counts[2] - old[2] < counts[1] - old[1]
            ):
                raise ValueError("Growth removed earlier pixels")
        changes[key] = [w, h, [measured[k][1:] for k in MODES]]
    return {"probe": record["probe"], "eligible": changes}


def apply(rows, study, mode, limit=192):
    idx = MODES.index(mode)
    result = rows.copy()
    for key, (w, h, options) in study["eligible"].items():
        if max(w, h) <= limit:
            result[key] = [rows[key][0], *options[idx]]
    return result


def collect(root, directory):
    out = {}
    for name, pairs in baseline(root).items():
        out[name] = {}
        for seed, rows in pairs.items():
            with lzma.open(directory / f"{name}_{seed}.xz") as f:
                out[name][seed] = compact(rows, json.load(f))
    return out


def paired_change(rows, selected):
    """Resample images within one fit, keeping each prediction pair together."""

    def dice(row):
        t, h, p = row
        return 200 * h / (t + p)

    diff = np.array(
        [
            dice(selected[k]) - dice(v)
            for k, v in rows.items()
            if k.startswith("structural_anomalies/")
        ]
    )
    sample = np.random.default_rng(42).choice(diff, (10000, len(diff))).mean(axis=1)
    return {
        "better": int((diff > 0).sum()),
        "worse": int((diff < 0).sum()),
        "mean_change": float(diff.mean()),
        "bootstrap_interval": np.quantile(sample, [0.025, 0.975]).tolist(),
    }


def replay(root, archive):
    from .fragment_extent import LIMIT, enable_growth

    if tuple(archive["modes"]) != MODES:
        raise ValueError("Proposal order changed")
    data = baseline(root)
    results = {}
    for name, pairs in data.items():
        results[name] = {}
        for seed, rows in pairs.items():
            study = archive["studies"][name][seed]
            enabled = enable_growth(study["probe"])
            selected = apply(rows, study, "jitter_grow0", LIMIT) if enabled else rows
            results[name][seed] = {
                "enabled": enabled,
                "changed": sum(selected[k] != v for k, v in rows.items()),
                "prior": summarize(rows),
                "paired_structural": paired_change(rows, selected),
                "selected": summarize(selected),
                "controls": {
                    mode: summarize(apply(rows, study, mode, LIMIT))
                    for mode in ("dilate1", "fragment_grow0", "jitter_grow0")
                },
            }
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, nargs="?")
    args = parser.parse_args()
    root = Path(".")
    if args.directory:
        archive = {"modes": MODES, "studies": collect(root, args.directory)}
        print(json.dumps(archive, allow_nan=False, separators=(",", ":")))
    else:
        archive = read_report(root / "normal_parts_fragment_extent_results.json.xz")
        print(json.dumps(replay(root, archive), indent=2))

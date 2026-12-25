"""Recount all test images including unchanged masks from previous studies."""

import argparse
import json
from pathlib import Path

from .context_absence import complete
from .paired_code_results import summarize


def baseline(base, pixels, absence):
    records = {}
    for key, (t, _, _, h, p, links) in base["images"].items():
        if links:
            h, p = pixels["images"][key]["neural"]
        if key in absence["images"] and complete(
            absence["scores"][key], absence["threshold"]
        ):
            h, p = absence["images"][key]["missing"]
        records[key] = (t, h, p)
    return records


def compare(base, pixels, absence, span):
    if any(
        r["links"] != base["links"] or r["evidence"] != base["evidence"]
        for r in (span, pixels, absence)
    ):
        raise ValueError("Inconsistent trained links")
    records = baseline(base, pixels, absence)
    if not span["images"].keys() <= records.keys():
        raise ValueError("Unexpected image")
    results = {}
    for method in (
        "prior",
        "union",
        "hull",
        "localized",
        "width_only",
        "position_only",
    ):
        rows = {}
        wins = losses = 0
        for key, (t, h, p) in records.items():
            a, b = h, p
            if key in span["images"]:
                item = span["images"][key]
                if [h, p] != item["prior"]:
                    raise ValueError("Inconsistent previous prediction")
                if method in ("width_only", "position_only"):
                    if (method == "position_only") == (item["kind"] == "position"):
                        a, b = item["union"]
                else:
                    a, b = item[method]
            if key.startswith("logical_anomalies/"):
                wins += int(a * (p + t) > h * (b + t))
                losses += int(a * (p + t) < h * (b + t))
            rows[key] = [t, 0, 0, a, b, []]
        stats = summarize(rows, True)
        if stats is not None:
            stats.update(wins=wins, losses=losses)
        results[method] = stats
    return results


def archives(root):
    return [
        json.loads((root / f"normal_parts_{name}_results.json").read_text())
        for name in ("paired_code", "code_pixels", "context_absence")
    ]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--root", type=Path, default=Path("."))
    args = parser.parse_args()
    prior = archives(args.root)
    span = json.loads(args.archive.read_text())
    for name, runs in prior[0].items():
        for seed in runs:
            result = compare(*(info[name][seed] for info in prior), span[name][seed])
            for method, stats in result.items():
                print(name, seed, method, stats)

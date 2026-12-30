"""Audit the end-to-end logical predictions against the separate experiments."""

import argparse
from pathlib import Path

from normal_parts.read_report import read_report

from .material_span_results import archives, baseline
from .paired_code_results import summarize


def audit(records, previous, span, scale):
    if records.keys() != previous.keys():
        raise ValueError("Different test images")
    for key, row in records.items():
        t, h, p = previous[key]
        if t != row["truth"] or [h, p] != row["prior"]:
            raise ValueError("Previous counts changed at " + key)
        expected = span["images"].get(key, {}).get("union", [h, p])
        if row["union"] != expected:
            raise ValueError("Span counts changed at " + key)
        event = scale.get("images", {}).get(key)
        whole = [t, row["area"]]
        for name, source in (("global_union", "union"), ("combined", "local")):
            if row[name] != (whole if event and event[1] else row[source]):
                raise ValueError("Whole-frame counts changed at " + key)


def metrics(records, method, *, exclude_full=False):
    rows = {}
    changed = lost = 0
    for key, row in records.items():
        t = row["truth"]
        if exclude_full and t == row["area"]:
            continue
        a, b = row[method]
        if not 0 <= b <= row["area"] or a < max(0, t + b - row["area"]):
            raise ValueError("Impossible area")
        h, p = row["prior"]
        rows[key] = [t, 0, 0, a, b, []]
        if key.startswith("logical_anomalies/"):
            changed += int(a * (p + t) > h * (b + t))
            lost += int(a * (p + t) < h * (b + t))
    result = summarize(rows, True)
    if result:
        result.update(improved=changed, worse=lost)
    return result


def verify(root, records):
    prior = archives(root)
    span, scale = [
        read_report(
            root
            / (
                f"normal_parts_{name}_results.json"
                + (".xz" if name == "linked_scan" else "")
            )
        )
        for name in ("material_span", "span_scale")
    ]
    if set(records) != set(prior[0]):
        raise ValueError("Missing product")
    for name, runs in prior[0].items():
        for seed in runs:
            previous = baseline(*(info[name][seed] for info in prior))
            audit(records[name][seed], previous, span[name][seed], scale[name][seed])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--exclude-full", action="store_true")
    args = parser.parse_args()
    records = read_report(args.archive)
    verify(args.root, records)
    for name, runs in records.items():
        for seed, rows in runs.items():
            for method in (
                "prior",
                "union",
                "local",
                "global_union",
                "combined",
                "continuity",
                "confirmed",
                "profile",
            ):
                print(
                    name,
                    seed,
                    method,
                    metrics(rows, method, exclude_full=args.exclude_full),
                )

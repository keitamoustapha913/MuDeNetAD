"""Recount conditional replacements against all earlier spatial predictions."""

import argparse
from pathlib import Path

from normal_parts.read_report import read_report

from .linked_scan_results import metrics

METHODS = (
    "path",
    "unfiltered",
    "context",
    "patch",
    "surroundings",
    "paired",
    "pattern",
    "located",
    "both",
    "visible",
    "unrestricted_band",
    "fixed_band",
    "band",
    "missing",
    "swap",
    "shift",
    "expected",
    "roles",
    "registered",
)


def recount(previous, record, method):
    proposals = record["images"]
    if proposals.keys() != previous.keys():
        raise ValueError("Incomplete coverage")
    rows = {}
    changes = []
    for key, item in proposals.items():
        old = previous[key]
        if (item["truth"], item["area"]) != (old["truth"], old["area"]):
            raise ValueError("Changed reference at " + key)
        if ("paired" in item) != ("context" in item and "patch" in item) or (
            "paired" in item
        ) != ("surroundings" in item):
            raise ValueError("Inconsistent support checks")
        for choice in ("context", "patch", "paired"):
            if choice in item and item[choice] != item.get("unfiltered"):
                raise ValueError("The support check changed the proposed mask")
        if "paired" in item:
            a, b = item["paired"]
            h, p = item["surroundings"]
            if not 0 <= a - h <= b - p:
                raise ValueError("Invalid local extension")
        if "visible" in item and item["visible"] != item.get("both"):
            raise ValueError("Visibility changed the mask")
        if "both" in item:
            a, b = item["both"]
            h, p = item["located"]
            if not 0 <= a - h <= b - p:
                raise ValueError("Impossible pattern extension")
        h, p = old["path"]
        fallback = (
            item.get("paired", [h, p])
            if method in ("pattern", "located", "both", "visible")
            else [h, p]
        )
        if method in ("band", "unrestricted_band", "fixed_band"):
            fallback = item.get("visible", item.get("paired", [h, p]))
        if "band" in item and item["band"] != item.get("unrestricted_band"):
            raise ValueError("Support changed the band shape")
        if method in ("missing", "swap", "shift", "expected", "roles", "registered"):
            fallback = item.get("band", item.get("visible", item.get("paired", [h, p])))
        if "registered" in item and (
            "band" in item or item["registered"] != item.get("roles")
        ):
            raise ValueError("Invalid replacement")
        if "roles" in item:
            decisions = [item[k] for k in ("missing", "swap", "shift") if k in item]
            if decisions != [item["roles"]]:
                raise ValueError("Inconsistent role decision")
        a, b = item.get(method, fallback)
        t = item["truth"]
        rows[key] = {
            "truth": t,
            "area": item["area"],
            "prior": [0, 0],
            "selected": [a, b],
        }
        if key.startswith("logical_anomalies/"):
            changes.append(a * (p + t) - h * (b + t))
    result = metrics(rows, "selected")
    result.update(
        improved=sum(v > 0 for v in changes), worse=sum(v < 0 for v in changes)
    )
    return result


def verify(root, records):
    linked, paired = [
        read_report(
            root
            / (
                f"normal_parts_{name}_results.json"
                + (".xz" if name == "linked_scan" else "")
            )
        )
        for name in ("linked_scan", "paired_code")
    ]
    if records.keys() != paired.keys():
        raise ValueError("Incomplete product coverage")
    results = {}
    for name, runs in records.items():
        if runs.keys() != paired[name].keys():
            raise ValueError("Different seeds")
        for seed, record in runs.items():
            ref = paired[name][seed]
            if record["links"] != ref["links"]:
                raise ValueError("Changed links at " + name)
            if record["images"] or "size" in record:
                if len(record["links"]) != 1 or len(ref["evidence"]) < 2:
                    raise ValueError("Expected one partial relationship")
                results[name, seed] = {
                    key: recount(linked[name][seed], record, key) for key in METHODS
                }
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--root", type=Path, default=Path("."))
    args = parser.parse_args()
    for (name, seed), run in verify(args.root, read_report(args.archive)).items():
        for key, summary in run.items():
            print(name, seed, key, summary)

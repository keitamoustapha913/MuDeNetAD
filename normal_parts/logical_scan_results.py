"""Audit the assembled scan against the independent component experiments."""

import argparse
from pathlib import Path

from normal_parts.read_report import read_report

from .audit import GOALS


def summarize(images):
    result = {}
    for group, threshold in GOALS.items():
        rows = [
            v
            for key, v in images.items()
            if group == "combined" or key.startswith(("good/", group + "/"))
        ]
        t, h, p = map(sum, zip(*rows, strict=True))
        individual = [2 * b / (a + c) for a, b, c in rows if a]
        dice = 2 * h / (t + p)
        result[group] = {
            "dice": 100 * dice,
            "mean": 100 * sum(individual) / len(individual),
            "misses": individual.count(0),
            "defects": len(individual),
            "passed": dice > threshold,
        }
    result["clean"] = sum(
        p > 0 for k, (_, _, p) in images.items() if k.startswith("good/")
    )
    result["structural_alarms"] = sum(
        p > 0
        for k, (_, _, p) in images.items()
        if k.startswith("structural_anomalies/")
    )
    return result


def sources(root):
    return {
        name: read_report(
            root
            / (
                f"normal_parts_{name}_results.json"
                + (".xz" if name == "linked_scan" else "")
            )
        )
        for name in (
            "composition_benchmark",
            "linked_scan",
            "role_mass",
            "structure_scan",
            "mobile_scan",
            "partial_context",
            "patch_origin",
        )
    }


def reference(data, name, seed):
    """Choose the prior experiment from normal fit evidence, never test overlap."""
    if name in data["mobile_scan"]:
        run = data["mobile_scan"][name][seed]
        return "mobile", {
            k: [v["truth"], *v["ranked"]] for k, v in run["images"].items()
        }
    spatial = data["linked_scan"][name][seed]
    partial = data["partial_context"][name][seed]
    if "size" in partial:
        rows = {}
        for key, item in partial["images"].items():
            mask = next(
                (
                    item[k]
                    for k in ("registered", "band", "visible", "paired")
                    if k in item
                ),
                spatial[key]["path"],
            )
            rows[key] = [item["truth"], *mask]
        return "partial", rows
    if partial["links"]:
        return "linked", {k: [v["truth"], *v["path"]] for k, v in spatial.items()}
    mass = data["role_mass"][name][seed]["original"]
    learned = mass["mass"]["learned"]
    if learned and learned["limit"] is not None:
        erased = data["structure_scan"][name][seed]["original"]["aligned"]
        rows = {}
        for key, item in mass["images"].items():
            mask = item.get("repeat", erased.get(key, [0, 0]))
            rows[key] = [item["foreground"], *mask[:2]]
        return "repeated", rows
    regions = data["patch_origin"][name][seed]
    if regions["reliability"] > 0.90:
        return "regions", {
            k: [v["truth"], *v["consensus"]] for k, v in regions["images"].items()
        }
    return "spatial", {k: [v["truth"], *v["path"]] for k, v in spatial.items()}


def audit(data, name, seed, run):
    baseline = data["composition_benchmark"]["runs"][name][seed]
    if (run["train"], run["validation"]) != (
        baseline["train_images"],
        baseline["validation_images"],
    ):
        raise ValueError(f"Different normal splits for {name}")
    route, expected = reference(data, name, seed)
    if run["route"] != route:
        raise ValueError(f"Different selection for {name}/{seed}")
    images = run["images"]
    if images.keys() != baseline["counts"].keys() or images.keys() != expected.keys():
        raise ValueError(f"Different test images for {name}/{seed}")
    for key, counts in images.items():
        t, h, p = counts
        if (
            not 0 <= h <= min(t, p)
            or baseline["counts"][key][2] != t
            or counts != expected[key]
        ):
            raise ValueError(
                f"Different counts for {name}/{seed}/{key}: {counts} vs {expected[key]}"
            )
    return summarize(images)


def verify(root, runs):
    data = sources(root)
    baseline = data["composition_benchmark"]["runs"]
    if runs.keys() != baseline.keys() or any(
        v.keys() != baseline[k].keys() for k, v in runs.items()
    ):
        raise ValueError("Incomplete products or seeds")
    return {
        (name, seed): audit(data, name, seed, run)
        for name, records in runs.items()
        for seed, run in records.items()
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--root", type=Path, default=Path("."))
    args = parser.parse_args()
    runs = read_report(args.archive)
    for (name, seed), result in verify(args.root, runs).items():
        print(name, seed, runs[name][seed]["route"], result)

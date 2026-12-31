"""Audit learned pair selection and compare it with fixed outline choices."""

import argparse
import json
from pathlib import Path

import numpy as np

from .outline_pairs import OutlineRanker, training
from .read_report import read_report
from .verified_pair_results import validate


def audit(record, reference):
    if (
        record["limits"] != reference["limits"]
        or record["images"].keys() != reference["images"].keys()
    ):
        raise ValueError("Different normal limits or evaluation images")
    good = {key.split("/")[1] for key in record["images"] if key.startswith("good/")}
    if not record["stress"] or not record["stress"].keys() <= good:
        raise ValueError("Invalid normal stress set")
    for split in ("train", "validation", "stress", "images"):
        for key, (t, counts, x, old) in record[split].items():
            if split == "images":
                truth, prior = reference["images"][key]
                if (
                    truth != t
                    or prior.get("both") != (counts[0] if counts else None)
                    or prior.get("enclosing") != old
                ):
                    raise ValueError("Different contour control")
            elif t <= 0:
                raise ValueError("Missing synthetic target")
            for h, p in counts:
                validate([t, h, p], t)
                if not p:
                    raise ValueError("Empty proposal")
            if old is not None and (old not in counts or len(counts) < 2):
                raise ValueError("Missing selected mask")
            if (
                len(x) != 2 * max(0, len(counts) - 1)
                or any(len(row) != 9 for row in x)
                or not np.isfinite(x).all()
            ):
                raise ValueError("Invalid pair measurements")
            for j in range(1, len(counts)):
                a, b = np.asarray(x[2 * j - 2 : 2 * j])
                p, q = counts[0][1], counts[j][1]
                if (
                    not np.allclose(
                        a[[1, 0, 4, 3, 5, 6, 7, 8]], b[[0, 1, 3, 4, 5, 6, 7, 8]]
                    )
                    or not np.allclose([a[2], b[2]], [p / (p + q), q / (p + q)])
                    or not np.isclose(p * a[0], q * a[1], atol=1e-4)
                    or min(a) < 0
                    or max(a[:2]) > 1
                ):
                    raise ValueError("Inconsistent pair geometry")


def decisions(row, models):
    _t, counts, features, old = row
    result = {
        "enclosing": old,
        "first": counts[0] if features else None,
        "largest": max(counts, key=lambda hp: hp[1]) if features else None,
    }
    for key, model in models.items():
        i = model.choose(features)
        result[key] = None if i is None else counts[i]
    return result


def compare(rows, models):
    total = {}
    pairs = 0
    for row in rows.values():
        t, _counts, features, _old = row
        if not features:
            continue
        pairs += 1
        for key, hp in decisions(row, models).items():
            h, p = hp or (0, 0)
            total[key] = total.get(key, 0) + 200 * h / max(1, t + p)
    return {
        "images": len(rows),
        "pairs": pairs,
        "mean": {k: x / pairs for k, x in total.items()},
    }


def evaluate(data, seed, baseline=None):
    sets = {
        name: training(r["train"])
        for name, r in data.items()
        if any(v[2] for v in r["train"].values())
    }
    shared = OutlineRanker.fit(list(sets.values()), seed)
    pairwise = OutlineRanker.fit(list(sets.values()), seed, pairwise=True)
    result = {}
    for name, r in data.items():
        others = [s for k, s in sets.items() if k != name]
        models = {
            "shared": shared,
            "pairwise": pairwise,
            "held": OutlineRanker.fit(others, seed),
            "appearance": OutlineRanker.fit(others, seed, geometry=False),
        }
        out = {k: compare(r[k], models) for k in ("validation", "stress")}
        if baseline is not None:
            rows = baseline[name][str(seed)]
            changes = {k: {} for k in ("first", "largest", "enclosing", *models)}
            for key, row in r["images"].items():
                t, _, area = rows[key]
                if t != row[0]:
                    raise ValueError("Changed truth")
                if not area:
                    for method, hp in decisions(row, models).items():
                        if hp:
                            changes[method][key] = [t, *hp]
            out["updates"] = changes
        for group in ("good", "structural_anomalies", "logical_anomalies"):
            out[group] = compare(
                {k: v for k, v in r["images"].items() if k.startswith(group + "/")},
                models,
            )
        result[name] = out
    return result


def aggregate(products):
    report = {}
    for group in (
        "validation",
        "stress",
        "structural_anomalies",
        "logical_anomalies",
        "good",
    ):
        groups = [v[group] for v in products.values()]
        total = sum(v["pairs"] for v in groups)
        keys = set().union(*(v["mean"] for v in groups))
        report[group] = {
            "images": sum(v["images"] for v in groups),
            "pairs": total,
            "mean": {
                k: sum(v["mean"].get(k, 0) * v["pairs"] for v in groups) / total
                for k in sorted(keys)
            },
        }
    return report


def run(root, directory=None):
    old = json.loads((root / "normal_parts_closed_edges_results.json").read_text())
    data = (
        {name: json.loads((directory / f"{name}.json").read_text()) for name in old}
        if directory
        else read_report(root / "normal_parts_outline_pairs_results.json.xz")
    )
    if old.keys() != data.keys():
        raise ValueError("Incomplete coverage")
    for name, r in data.items():
        audit(r, old[name])
    if directory:
        return data
    from .landmark_offset_results import run as earlier

    baseline = earlier(root, return_rows=True)
    reports = {}
    for seed in (42, 7):
        products = evaluate(data, seed, baseline)
        reports[seed] = {"products": products, "summary": aggregate(products)}
    return reports


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, nargs="?")
    print(
        json.dumps(
            run(Path("."), parser.parse_args().directory),
            allow_nan=False,
            separators=(",", ":"),
        )
    )

"""Recount alignment error, logical masks, and false alarms from per-image records."""

import argparse
import json
import lzma
from pathlib import Path

import numpy as np


def load_archive(path):
    if path.suffix == ".xz":
        with lzma.open(path) as stream:
            return json.load(stream)
    return json.loads(path.read_text())


def metrics(record, condition, method):
    if method == "selected":
        method = record["selected"]
    distances = []
    changes = []
    h = p = t = clean = structural = 0
    individual = []
    for key, pair in record["images"].items():
        row = pair[condition]
        delta = np.array(pair["delta"]) if condition == "shifted" else np.zeros(2)
        residual = np.array(row[method][:2]) - delta
        distances.append(residual @ residual)
        change = residual - pair["original"][method][:2]
        changes.append(change @ change)
        values = row[method][2:]
        a, b = values if values else (0, 0)
        c = row["truth"]
        if not (0 <= a <= min(b, c)):
            raise ValueError("Invalid overlap")
        if key.startswith("structural_anomalies/"):
            structural += int(b > 0)
            continue
        h += a
        p += b
        t += c
        if key.startswith("good/"):
            clean += int(b > 0)
        elif c:
            individual.append(2 * a / (b + c))
    result = {
        "images": len(distances),
        "rmse": float(np.sqrt(np.mean(distances))),
        "change_rmse": float(np.sqrt(np.mean(changes))),
    }
    if record["limits"][condition]:
        result.update(
            dice=2 * h / (p + t),
            mean=float(np.mean(individual)),
            clean=clean,
            structural=structural,
            overlap=sum(v > 0 for v in individual),
        )
    return result


def summarize(data):
    return {
        product: {
            seed: {
                condition: {
                    m: metrics(row, condition, m)
                    for m in ("prior", "bounded", "neural", "free", "selected")
                }
                for condition in ("original", "shifted")
            }
            for seed, row in runs.items()
        }
        for product, runs in data.items()
    }


def resample(data, *, draws=5000, seed=42):
    """Use one resampled image mix across both seeds, shifts and estimators."""
    from .image_bootstrap import interval, weights

    if draws < 1:
        raise ValueError("Expected positive resample count")
    rng = np.random.default_rng(seed)
    changes = {}
    for _, runs in sorted(data.items()):
        ref = next(iter(runs.values()))["images"]
        keys = []
        blocks = []
        for group in ("good", "logical_anomalies", "structural_anomalies"):
            ids = sorted(k for k in ref if k.startswith(group + "/"))
            keys.extend(ids)
            blocks.append(weights(len(ids), draws, rng))
        mult = np.hstack(blocks).astype(float)
        for record in runs.values():
            if record["images"].keys() != ref.keys():
                raise ValueError("Unpaired image sets")
            for condition in ("original", "shifted"):
                rows = [record["images"][k] for k in keys]
                target = (
                    np.array([v["delta"] for v in rows])
                    if condition == "shifted"
                    else np.zeros((len(rows), 2))
                )
                estimates = {}
                for name in ("prior", "bounded", "selected"):
                    method = record["selected"] if name == "selected" else name
                    values = [v[condition][method] for v in rows]
                    offsets = np.array([v[:2] for v in values])
                    result = {
                        "rmse": np.sqrt(
                            (mult @ ((offsets - target) ** 2).sum(1)) / len(keys)
                        )
                    }
                    if record["limits"][condition]:
                        keep = len(keys) - blocks[-1].shape[1]
                        h, p = np.array([v[2:] or [0, 0] for v in values[:keep]]).T
                        truth = np.array([v[condition]["truth"] for v in rows[:keep]])
                        result["dice"] = (
                            2 * (mult[:, :keep] @ h) / (mult[:, :keep] @ (p + truth))
                        )
                    estimates[name] = result
                for baseline in ("prior", "bounded"):
                    for k, v in estimates["selected"].items():
                        name = f"{condition}_{k}_vs_{baseline}"
                        changes.setdefault(name, []).append(v - estimates[baseline][k])
    return {k: interval(np.mean(v, axis=0)) for k, v in changes.items()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--resample", action="store_true")
    args = parser.parse_args()
    evaluate = resample if args.resample else summarize
    print(json.dumps(evaluate(load_archive(args.archive)), allow_nan=False, indent=2))

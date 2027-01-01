"""Audit the linear control and score the shared nonlinear heads."""

import json
from pathlib import Path

import numpy as np

from .live_evaluate import report
from .ring_exchange_results import read


def data(seed, experiment="ref"):
    suffix = {"ref": "ref_", "reordered": "", "transfer": "transfer_"}[experiment]
    reference = read(Path("normal_parts_conserved.xz"))[str(seed)]
    rows = {}
    ratios = {}
    for line in Path(f"shared_totals_{suffix}{seed}.txt").read_text().splitlines():
        p, s, diag, images = json.loads(line)
        old = reference[p]["images"]
        if p in rows or s != seed or images.keys() != old.keys():
            raise ValueError("Photo coverage changed")
        for key, (n, pred) in images.items():
            size, raw = old[key]
            expected = {
                k.removeprefix("learned_"): v
                for k, v in raw.items()
                if k.startswith("learned_")
            }
            actual = {
                k.removeprefix("linear_"): v
                for k, v in pred.items()
                if k.startswith("linear_")
            }
            if n != size or (experiment == "ref" and actual != expected):
                raise ValueError((p, key, actual, expected))
            for h, a in pred.values():
                if not 0 <= h <= min(n, a):
                    raise ValueError("Invalid counts")
        for name in ("intact", "shuffled"):
            v = np.asarray(diag[name])
            if v.shape != (2, 8) or not np.isfinite(v).all() or (v <= 0).any():
                raise ValueError("Invalid variance ratios")
        rows[p] = images
        ratios[p] = diag
    if rows.keys() != reference.keys():
        raise ValueError("Incomplete coverage")
    return rows, ratios


def scores(rows, method):
    return report(
        {
            p: {
                k: [n, *options.get(method, [0, 0])]
                for k, (n, options) in images.items()
            }
            for p, images in rows.items()
        }
    )


def summary(metrics):
    logical = metrics["logical_anomalies"]
    return [
        round(x, 3)
        for x in (
            logical["pooled"],
            logical["mean"],
            metrics["structural_anomalies"]["pooled"],
            metrics["combined"]["pooled"],
        )
    ] + [logical["overlap"], logical["healthy_alarms"]]


def compare(experiment):
    for seed in (42, 7):
        rows, ratios = data(seed, experiment)
        for p, d in ratios.items():
            print(seed, p, *[np.mean(d[k][1]).round(4) for k in ("intact", "shuffled")])
        for kind in ("linear", "shuffled", "intact"):
            for mode in ("support", "local"):
                for count in (1, 4, 8):
                    key = f"{kind}_{mode}{count}"
                    stats = scores(rows, key)
                    print(
                        seed,
                        key,
                        summary(stats["all"]),
                        summary(stats["products"]["screw_bag"]),
                        budget(rows, key),
                    )


def error_budget(images, method):
    """Split mean logical Dice loss into silent, misplaced and partial masks."""
    silent = wrong = 0
    partial = 0.0
    n = 0
    for key, (size, maps) in images.items():
        if not key.startswith("logical_anomalies/"):
            continue
        n += 1
        hits, area = maps.get(method, [0, 0])
        if not area:
            silent += 1
        elif not hits:
            wrong += 1
        else:
            partial += 1 - 2 * hits / (size + area)
    return n, silent, wrong, 100 * partial / n


def budget(rows, method):
    all_rows = {
        f"logical_anomalies/{p}/{k}": v
        for p, r in rows.items()
        for k, v in r.items()
        if k.startswith("logical_anomalies/")
    }
    return error_budget(all_rows, method)


if __name__ == "__main__":
    for experiment in ("ref", "reordered", "transfer"):
        print(experiment)
        compare(experiment)

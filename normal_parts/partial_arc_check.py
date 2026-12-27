"""Audit partial round components using only their own inventory warnings."""

import json
import lzma
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .data import read
from .extent_mass_results import read as archive
from .extent_mass_results import report
from .logical_scan_results import summarize
from .partial_arc import fit, masks, polar, score
from .partial_parts import complete
from .peak_set import discover, observe


def position(row, radius):
    return (row[:-1, 2:] + 0.5) * radius / 4 - 0.5


def evaluate(root, models):
    training = [read(p) for p in sorted(root.glob("train/good/*.png"))]
    pop = discover(training[::12])
    radius = 2 * pop.radius
    train = np.stack(
        [polar(im, observe(im, pop)[0][: pop.count, 1:], radius) for im in training]
    )
    valid = [read(p) for p in sorted(root.glob("validation/good/*.png"))]
    saved = {}
    for seed in ("42", "7"):
        net = fit(train, int(seed))
        for hide in ("True", "False"):
            run = models[seed + hide]
            val = np.array(run["validation"])
            calibration = [
                float(
                    score(net, polar(im, position(row, radius), radius)).mean(1).max()
                )
                for im, row in zip(valid, val, strict=True)
            ]
            records = {}
            for key, raw in run["test"].items():
                row = np.array(raw)
                path = root / "test" / (key + ".png")
                im = read(path)
                points = position(row, radius)
                signals = score(net, polar(im, points, radius))
                quality = signals.mean(1)
                i = quality.argmax()
                shape = im.shape[:2]
                truth = (
                    load_mask(root, path.parent.name, path, shape)
                    if path.parent.name != "good"
                    else np.zeros(shape, bool)
                )
                records[key] = [
                    float(quality[i]),
                    int(i),
                    [
                        [int(truth.sum()), int((truth & mask).sum()), int(mask.sum())]
                        for mask in masks(shape, points[i], radius, signals[i])
                    ],
                ]
            saved[seed + hide] = {"validation": calibration, "test": records}
            print(seed, hide, max(calibration), flush=True)
    return saved


def replay(root_name, models, arcs):
    rounds = archive("peak_set_full")[root_name][1]
    material = archive("extent_mass")[root_name]
    dense = archive("extent_dense")[root_name]
    for name, s, variants in report():
        if name != root_name:
            continue
        prior = variants["box_both"]
        weak = min(v[0][1] for v in dense[s]["validation"])
        light = min(material[s]["validation"])
        eligible = {
            key
            for key in prior
            if rounds[key][1]["bounds" + s][2]
            and not (
                material[s]["details"][key][0] < light
                and dense[s]["details"][key][0][1] < weak
            )
        }
        for hide in ("True", "False"):
            run = models[s + hide]
            val = np.array(run["validation"])
            low = val[:, -1, 0].max()
            high = val[:, -2, 0].min()
            damage = arcs[s + hide]
            gate = max(damage["validation"])
            if (
                run["test"].keys() != prior.keys()
                or damage["test"].keys() != prior.keys()
            ):
                raise ValueError("Incomplete predicted inventory")
            for level, limit in [
                ("spare", low),
                ("mid", (low + high) / 2),
                ("p95", np.quantile(val[:, -1, 0], 0.95)),
            ]:
                ways = {
                    m: dict(prior)
                    for m in ["clear", "disk", "arc", "confident", "local"]
                }
                for key, base in prior.items():
                    if key not in eligible:
                        continue
                    row = np.array(run["test"][key])
                    severity, _, (disk, arc) = damage["test"][key]
                    if arc[0] != base[0] or disk[0] != base[0]:
                        raise ValueError("Inconsistent image areas")
                    if not complete(row, run["expected"], limit):
                        continue
                    ways["clear"][key] = [base[0], 0, 0]
                    ways["disk"][key] = disk
                    ways["arc"][key] = arc
                    ways["confident"][key] = arc if severity > gate else [base[0], 0, 0]
                    ways["local"][key] = arc if severity > gate else base
                yield s, hide, level, ways


if __name__ == "__main__":
    torch.set_num_threads(1)
    cv.setNumThreads(1)
    root = Path(sys.argv[1])
    models = archive("partial_parts")
    if len(sys.argv) == 2:
        result = evaluate(root, models)
        with lzma.open("normal_parts_partial_arc.xz", "wt") as f:
            json.dump(result, f, allow_nan=False)
    for s, hide, level, ways in replay(root.name, models, archive("partial_arc")):
        for method, rows in ways.items():
            summary = summarize(rows)
            print(
                s,
                hide,
                level,
                method,
                *[
                    round(summary[g]["dice"], 2)
                    for g in ("logical_anomalies", "structural_anomalies", "combined")
                ],
                summary["logical_anomalies"]["misses"],
                summary["clean"],
                sum(
                    k.startswith("structural") and v[2] > 100000
                    for k, v in rows.items()
                ),
            )

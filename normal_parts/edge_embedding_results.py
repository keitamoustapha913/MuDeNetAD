"""Recount local feature distance alarms with and without prior predictions."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from . import edge_embedding as ee
from . import shared_edges
from .data import read
from .edge_peak import counts
from .logical_scan_check import count
from .material_regions_results import summarize_rows
from .multi_vacancy_results import annotations
from .role_vacancy_check import GROUPS
from .shared_edges_results import compare as search_compare
from .surface_coherence_results import surface_rows

METHODS = ("large", "both", "wide", "margin", "guarded")


def collect(root, data, shape):
    output = {}
    for s in ("42", "7"):
        lim = ee.limits(v[s] for k, v in data.items() if k.startswith("cal/"))
        images = {}
        peaks_on_damage = np.zeros((2, 4), int)
        full = np.ones(shape, bool)
        for key, row in data.items():
            group, _stem = key.split("/")
            if group not in GROUPS:
                continue
            result = ee.candidate(row[s], lim, shape)
            if result is None and group != "structural_anomalies":
                continue
            truth = (
                np.zeros(shape, bool)
                if group == "good"
                else load_mask(root, group, root / "test" / (key + ".png"), shape)
            )
            if group == "structural_anomalies":
                for i, score in enumerate(ee.fields(row[s])):
                    peaks_on_damage[i] += counts(score, truth, full, lim[i])
            if result is None:
                continue
            peaks, masks = result
            images[key] = [peaks, [count(m, truth) for m in masks]]
        output[s] = {
            "limits": lim.tolist(),
            "images": images,
            "peaks": peaks_on_damage.tolist(),
        }
    return output


def compare(base, record, standalone=False):
    limits = np.asarray(record["limits"])
    images = record["images"]
    if (
        limits.shape != (2,)
        or not np.isfinite(limits).all()
        or min(limits) <= 0
        or not images.keys() <= base.keys()
    ):
        raise ValueError("Invalid reference")
    out = {}
    for k, (t, old) in base.items():
        prev = [0, 0] if standalone else old[-1]
        options = [prev] * len(METHODS)
        if k in images:
            peaks, masks = images[k]
            if len(peaks) != 2 or not np.isfinite(peaks).all() or peaks[1] <= limits[1]:
                raise ValueError("Invalid peaks")
            narrow, wide = masks
            for n, h, a in masks:
                if n != t or not 0 <= h <= min(n, a) or not 0 < a <= 640**2:
                    raise ValueError("Invalid area")
            if not 0 <= wide[1] - narrow[1] <= wide[2] - narrow[2]:
                raise ValueError("Invalid nested areas")
            if not prev[1]:
                both = peaks[0] > limits[0]
                options = [
                    narrow[1:],
                    narrow[1:] if both else prev,
                    wide[1:] if both else prev,
                    narrow[1:] if np.all(peaks > 1.1 * limits) else prev,
                    wide[1:] if ee.accept(peaks, limits) else prev,
                ]
        out[k] = (t, [prev, *options])
    return out


def consensus_rows(items, records, seed, standalone=False):
    if set(records) != {"42", "7"} or seed not in (42, 7):
        raise ValueError("Expected seeds 42 and 7")
    rows = compare(items, records[str(seed)], standalone)
    other = compare(items, records["7" if seed == 42 else "42"], standalone)
    for k, (_, opts) in rows.items():
        opts.append(opts[-1] if other[k][1][-1][1] else opts[0])
    return rows


def after_search(base, seed):
    archive = json.loads(Path("normal_parts_edge_search_adjusted.json").read_text())
    return {
        p: search_compare(items, archive[p]["records"]["expanded"], seed)
        for p, items in base.items()
    }


def evaluate(base, records, seed, standalone=False):
    if base.keys() != records.keys():
        raise ValueError("Product set changed")
    return summarize_rows(
        (
            (p, consensus_rows(items, records[p], seed, standalone))
            for p, items in base.items()
        ),
        (*METHODS, "agreement"),
    )


def measure(root, models):
    files = {"cal": root / "validation/good", **{g: root / "test" / g for g in GROUPS}}
    params = {
        s: ee.fit_local(
            ee.embed(read(path), m)
            for path in sorted((root / "train/good").glob("*.png"))[::5]
        )
        for s, m in models.items()
    }
    data = {}
    for group, folder in files.items():
        for path in sorted(folder.glob("*.png")):
            image = read(path)
            data[group + "/" + path.stem] = {
                s: ee.distance(ee.embed(image, m), params[s]) for s, m in models.items()
            }
    return collect(root, data, image.shape[:2])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    parser.add_argument("--fit", action="store_true")
    args = parser.parse_args()
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    if args.fit:
        _, models = shared_edges.fit(args.roots)
        print(
            json.dumps(
                {r.name: measure(r, models) for r in args.roots},
                separators=(",", ":"),
                allow_nan=False,
            )
        )
    else:
        truth = annotations(args.roots)
        records = json.loads(
            Path("normal_parts_edge_embedding_results.json").read_text()
        )
        for seed in (42, 7):
            base = dict(surface_rows(truth, seed))
            print(
                json.dumps(
                    [
                        seed,
                        "after_search",
                        evaluate(after_search(base, seed), records, seed),
                    ]
                )
            )
            for standalone in (True, False):
                print(
                    json.dumps(
                        [seed, standalone, evaluate(base, records, seed, standalone)]
                    )
                )

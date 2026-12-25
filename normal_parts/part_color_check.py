"""Audit color evidence for missed peaks on normal and anomalous images."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch
from scipy.spatial.distance import cdist

from .absence import proposals
from .absence_check import collect, compare
from .part_color import PartColor, sample_colors


def audit_space(training, validation, candidates, seed):
    model = PartColor.fit(training, seed)
    reference = model.embed(training)
    random = PartColor.fit(training, seed, steps=0)
    initial = random.embed(training)

    def moments(x):
        return np.column_stack([x.mean(1), x.std(1)])

    def scores(x):
        return np.column_stack(
            [
                model.scores(x, reference),
                cdist(random.embed(x), initial).min(1),
                cdist(moments(x), moments(training)).min(1),
            ]
        )

    limit = scores(validation).max(0)
    return (scores(candidates) > limit).tolist()


def examine(root, seed):
    samples = {"train": [], "validation": [], "test": []}
    keys = []

    def record(split, model, image, center, mask):
        regions = proposals(model, image, center, mask)
        samples[split].append([sample_colors(image, m, seed) for m in regions])

    def test(path, model, image, center, mask):
        keys.append(path.parent.name + "/" + path.stem)
        record("test", model, image, center, mask)

    data = collect(root, seed, measure=test, measure_normal=record)
    if not keys:
        return data, {}
    evidence = {}
    for j, kind in enumerate(("projected", "visible")):
        arrays = [
            np.stack(samples[split])[:, j] for split in ("train", "validation", "test")
        ]
        evidence[kind] = dict(zip(keys, audit_space(*arrays, seed), strict=True))
    return data, evidence


def run(roots, seed):
    profiles, evidence = {}, {}
    for root in roots:
        profiles[root.name], evidence[root.name] = examine(root, seed)
    return {"decisions": compare(profiles, seed), "evidence": evidence}


METHODS = ("classifier", "embedding", "random", "moments")


def summarize(report, archive):
    """Reuse audited proposal counts only after matching every candidate decision."""
    if report["decisions"] != archive["decisions"]:
        raise ValueError("The vacancy decisions and archived masks do not match")
    results = {}
    for product, groups in archive["counts"].items():
        features = report["evidence"][product]
        for group, records in groups.items():
            decisions = report["decisions"][product][group]
            for key, pair in records.items():
                sample = group + "/" + key
                missing = key in decisions["held_out"]
                peak_weak = key in decisions["baseline"]
                selected = "projected" if missing else "visible"
                hits, pixels, truth = pair[selected]
                for i, method in enumerate(METHODS):
                    expected = features["projected"][sample][i]
                    seen = features["visible"][sample][i]
                    choices = {
                        "visible": missing or seen,
                        "projected": missing or expected,
                        "both": missing or (expected and seen),
                        "confirmed": (missing and peak_weak) or (not missing and seen),
                        "selected": expected if missing else seen,
                    }
                    for check, accept in choices.items():
                        row = results.setdefault(check + "_" + method, [])
                        row.append(
                            (hits if accept else 0, pixels if accept else 0, truth)
                        )
    summary = {}
    for method, records in results.items():
        h, p, t = map(sum, zip(*records, strict=True))
        scores = [2 * x / (y + z) for x, y, z in records if z]
        summary[method] = {
            "hits": h,
            "predicted": p,
            "foreground": t,
            "dice": 2 * h / (p + t) if p + t else None,
            "mean_defective_dice": float(np.mean(scores)) if scores else None,
            "misses": scores.count(0),
            "good_alarms": sum(int(y > 0 and z == 0) for x, y, z in records),
        }
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", type=Path, nargs="+")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--archive", type=Path)
    args = parser.parse_args()
    if len({root.name for root in args.roots}) != len(args.roots):
        parser.error("Product folders need distinct names")
    torch.set_num_threads(2)
    cv.setNumThreads(1)
    report = run(args.roots, args.seed)
    if args.archive:
        archive = json.loads(args.archive.read_text())[str(args.seed)]
        report["summary"] = summarize(report, archive)
    print(json.dumps(report))

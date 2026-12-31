"""Audit learned crop placement against the previous center check."""

import argparse
import json
from pathlib import Path

import numpy as np

from . import item_film_results as previous
from .material_regions_results import summarize_rows
from .multi_vacancy_results import annotations
from .pose_shortfall import SEEDS


def summary(checks):
    # All edits and items from a source photo stay together during resampling.
    scores = np.asarray([c["by_image"] for c in checks])
    if (
        scores.ndim != 3
        or scores.shape[2] != 3
        or not scores.size
        or not np.isfinite(scores).all()
        or scores.min() < 0
        or scores.max() > 100
    ):
        raise ValueError("Invalid photo scores")
    for row, c in zip(scores, checks, strict=True):
        if not np.allclose(row.mean(0), c["dice"]):
            raise ValueError("Inconsistent mean")
        accepted = np.asarray(c["accepted"])
        if accepted.shape != (4, 3) or not np.all(
            (0 <= accepted) & (accepted <= c["size"])
        ):
            raise ValueError("Invalid acceptance counts")
        detected = np.asarray(c["detected"])
        if (
            detected.shape != (3,)
            or not 0 <= c["available"] <= c["size"]
            or not np.all(
                (0 <= detected) & (detected <= np.minimum(c["available"], accepted[2]))
            )
        ):
            raise ValueError("Invalid detection counts")
    means = scores.mean(0)
    gains = means[:, 1:] - means[:, :1]
    ids = np.random.default_rng(42).integers(len(gains), size=(5000, len(gains)))
    return {
        "dice": means.mean(0).tolist(),
        "gain_interval": np.percentile(
            gains[ids].mean(1), [2.5, 97.5], axis=0
        ).T.tolist(),
    }


def compare(items, original, record):
    old = previous.compare(items, original)
    if (original is None) != (record is None):
        raise ValueError("Changed eligible products")
    tests = {} if record is None else record["test"]
    if original is not None:
        expected = {
            k: [v[1], v[4]] for k, v in original["test"].items() if v[1] is not None
        }
        if expected != {k: v[:2] for k, v in tests.items()}:
            raise ValueError("Changed film evidence")
    result = {}
    for k, (n, options) in old.items():
        row = [options[5], options[0], options[0]]
        if k in tests:
            plain, _, a, b = tests[k]
            for i, counts in enumerate((a, b), 1):
                if counts is not None:
                    total, h, area = counts
                    if (
                        total != n
                        or not 0 <= h <= min(area, n)
                        or not 0 < area <= plain[2]
                        or h > plain[1]
                        or area - h > plain[2] - plain[1]
                    ):
                        raise ValueError("Invalid subset of film pixels")
                    row[i] = [h, area]
        result[k] = n, row
    return result


def product_rows(truth, records, seed):
    if records.keys() != truth.keys():
        raise ValueError("Unexpected product set")

    def archive(name):
        return json.loads(Path(f"normal_parts_{name}_results.json").read_text())

    inputs = previous.prior.product_rows(truth, archive("item_detail"), seed)
    old = archive("item_film")
    return {p: compare(items, old[p], records[p]) for p, items in inputs.items()}


def report(truth, records, seed):
    data = product_rows(truth, records, seed)
    changes = {
        p: [sum(v[0] != v[j] for _, v in items.values()) for j in (1, 2)]
        for p, items in data.items()
    }
    return changes, summarize_rows(data.items(), ("net42", "net7"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    truth = annotations(parser.parse_args().roots)
    records = json.loads(Path("normal_parts_item_alignment_results.json").read_text())
    for p, r in records.items():
        if r is not None:
            for checks in r["validation"]:
                print(json.dumps([p, summary(checks)]))
    for seed in SEEDS:
        print(json.dumps([seed, *report(truth, records, seed)]), flush=True)

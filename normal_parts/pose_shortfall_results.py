"""Recount missing-part alarms and the cost of dropping model agreement."""

import argparse
import json
from pathlib import Path

import numpy as np

from . import edge_embedding_results as previous
from .material_regions_results import summarize_rows
from .multi_vacancy_results import annotations
from .pose_shortfall import SEEDS
from .surface_coherence_results import surface_rows

METHODS = ("single", "hull", "box", "majority")


def counts(rows, limit=3):
    x = np.asarray(rows)
    if (
        x.ndim != 2
        or x.shape[1] != len(SEEDS)
        or not len(x)
        or x.dtype.kind != "i"
        or x.min() < 0
        or x.max() > limit
    ):
        raise ValueError("Invalid pose counts")
    return x


def compare(items, record, seed, standalone=False):
    if record is not None:
        # Historical paired runs kept at most three candidate poses.
        limit = record.get("count_limit", 3)
        if type(limit) is not int or limit < 3:
            raise ValueError("Invalid pose count limit")
        limits = np.minimum(
            counts(record["training"], limit).min(0),
            counts(record["validation"], limit).min(0),
        )
        if min(limits) < 1 or record["test"].keys() != items.keys():
            raise ValueError("Invalid reference or image inventory")
    out = {}
    for key, (t, masks) in items.items():
        old = [0, 0] if standalone else masks[-1]
        opts = [old] * (len(METHODS) + 1)
        if record is not None:
            row, candidates = record["test"][key]
            expected = {
                str(s)
                for s, n, m in zip(SEEDS, counts([row], limit)[0], limits, strict=True)
                if n < m
            }
            if candidates.keys() != expected:
                raise ValueError("Missing or unexpected candidate")
            for proposals in candidates.values():
                if len(proposals) != 3:
                    raise ValueError("Expected three outlines")
                for n, h, a in proposals:
                    if n != t or not 0 <= h <= min(n, a) or not 0 < a <= 640**2:
                        raise ValueError("Invalid overlap")
                (_, h, a), (_, u, b) = proposals[1:]
                if not 0 <= h - u <= a - b:
                    raise ValueError("Filtered mask exceeds box")
            if not old[1] and str(seed) in candidates:
                options = [m[1:] for m in candidates[str(seed)]]
                opts[1] = options[-1]
                if len(candidates) == len(SEEDS):
                    opts[2:] = options
        out[key] = (t, opts)
    return out


def evaluate(base, records, seed, standalone=False):
    if records.keys() != base.keys():
        raise ValueError("Product set changed")
    return summarize_rows(
        (
            (p, compare(items, records[p], seed, standalone))
            for p, items in base.items()
        ),
        METHODS,
    )


def baseline(truth, seed):
    after = previous.after_search(dict(surface_rows(truth, seed)), seed)
    data = json.loads(Path("normal_parts_edge_embedding_results.json").read_text())
    return {
        p: previous.consensus_rows(items, data[p], seed) for p, items in after.items()
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    roots = parser.parse_args().roots
    truth = annotations(roots)
    records = json.loads(Path("normal_parts_pose_shortfall_results.json").read_text())
    for seed in SEEDS:
        base = baseline(truth, seed)
        for standalone in (True, False):
            print(
                json.dumps(
                    [seed, standalone, evaluate(base, records, seed, standalone)]
                )
            )

"""Audit a fixed soft 99th-percentile rotation-memory vote on both six-fit groups."""

import lzma
import sys
from contextlib import ExitStack
from itertools import combinations
from pathlib import Path

import numpy as np

from localization_metrics import load_mask

from .agreement_inspector import STARTS, vote
from .agreement_stability import estimate
from .data import read as image
from .independent_results import SEEDS, brief
from .rotation_results import evaluate, factors
from .substance_results import read
from .warning_cache import paths, score, unpack


def verify(root, main, extra, second, ref, records):
    groups = np.arange(12).reshape(2, 6)
    seen = set()
    with ExitStack() as stack:
        streams = [
            stack.enter_context(
                lzma.open(
                    (second if i >= 6 else main if i < 2 else extra) / f"{s}.bin.xz",
                    "rb",
                )
            )
            for i, s in enumerate(SEEDS)
        ]
        for path in paths(root):
            shape = image(path).shape[:2]
            key = path.parent.name + "/" + path.stem
            seen.add(key)
            masks = [
                unpack(f.read((int(np.prod(shape)) + 7) // 8), shape) for f in streams
            ]
            truth = (
                load_mask(root, path.parent.name, path, shape)
                if path.parent.name != "good"
                else np.zeros(shape, bool)
            )
            grid = [int(m[::8, ::8].sum()) for m in masks]
            cache = {}
            for rec in records.values():
                rows = rec["images"][key]
                if [v[0] if v else 0 for v in rows] != grid:
                    raise ValueError("Misaligned memory")
                weights = factors(rows, 1, "soft")
                expected = estimate(ref[key], groups, weights)
                for g, row in zip(groups, expected, strict=True):
                    token = (g[0], tuple(weights[g]))
                    if token not in cache:
                        cache[token] = score(
                            vote([masks[i] for i in g], weights[g]), truth
                        )
                    if cache[token] != row.tolist():
                        raise ValueError(f"Different direct decision on {key}")
        if any(f.read(1) for f in streams) or seen != ref.keys():
            raise ValueError("Incomplete audit")
    print("Matched", len(seen) * 2 * len(records), "direct decisions")


if __name__ == "__main__":
    data = read(Path("normal_parts_twelve_votes.json.xz"))
    records = {
        s: read(Path(f"normal_parts_rotation_memory_{s}.json.xz")) for s in STARTS
    }
    if len(sys.argv) > 1:
        verify(*map(Path, sys.argv[1:]), data, records)
    groups = np.array(list(combinations(range(12), 6)))
    for s, record in records.items():
        reports = evaluate(data, record, groups, 1, "soft")
        print(s, record["retrieved"], brief(reports[0]), brief(reports[-1]))
        for name in ("logical_anomalies", "structural_anomalies", "combined"):
            print(
                name,
                np.round(np.median([r[name]["dice"] for r in reports]), 4),
                sum(r[name]["passed"] for r in reports),
            )

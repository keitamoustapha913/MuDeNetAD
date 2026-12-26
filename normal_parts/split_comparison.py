"""Compare verified material priors to all three-of-six surface combinations."""

import json
import lzma
import sys
from contextlib import ExitStack
from itertools import combinations
from pathlib import Path

import numpy as np

from localization_metrics import load_mask

from .data import read as image
from .independent_results import brief
from .repair_audit import change
from .split_inspector import expand
from .substance_results import read, summarize
from .warning_cache import paths, score, unpack

STARTS = (42, 7, 13, 31, 17, 23)
GROUPS = list(combinations(range(6), 3))


def collect(root, folder, baseline):
    changes = {s: [{} for _ in GROUPS] for s in baseline}
    with ExitStack() as stack:
        streams = [
            stack.enter_context(lzma.open(folder / f"{tag}_{seed}.bin.xz", "rb"))
            for tag, seeds in (("base", baseline), ("split", STARTS))
            for seed in seeds
        ]
        seen = set()
        for path in paths(root):
            shape = image(path).shape[:2]
            key = path.parent.name + "/" + path.stem
            seen.add(key)
            masks = [
                unpack(stream.read((int(np.prod(shape)) + 7) // 8), shape)
                for stream in streams
            ]
            truth = (
                load_mask(root, path.parent.name, path, shape)
                if path.parent.name != "good"
                else np.zeros(shape, bool)
            )
            proposed = masks[len(baseline) :]
            active = {i for i, m in enumerate(proposed) if m.any()}
            for s, prior in zip(baseline, masks[: len(baseline)], strict=True):
                if score(prior, truth) != baseline[s]["images"][key]:
                    raise ValueError("Incorrect baseline")
                for i, group in enumerate(GROUPS):
                    if active.issuperset(group):
                        prediction = expand(prior, [proposed[j] for j in group])
                        if not np.array_equal(prior, prediction):
                            changes[s][i][key] = score(prediction, truth)
        if any(f.read(1) for f in streams) or any(
            seen != rec["images"].keys() for rec in baseline.values()
        ):
            raise ValueError("Incomplete coverage")
    return changes


def audit(baseline, changes):
    if changes.keys() != baseline.keys():
        raise ValueError("Unpaired fits")
    for s, records in changes.items():
        prior = baseline[s]["images"]
        print("previous", s, brief(summarize(prior)))
        for fallback in (False, True):
            results = []
            for j, updates in enumerate(records):
                if not updates.keys() <= prior.keys():
                    raise ValueError("Unexpected photograph")
                for k, (t, h, p) in updates.items():
                    a, b, c = prior[k]
                    if (
                        t != a
                        or not 0 <= b <= h <= t
                        or not 0 <= h - b <= p - c
                        or p <= c
                    ):
                        raise ValueError("Invalid added pixels")
                rows = prior | {
                    k: v for k, v in updates.items() if fallback or prior[k][2]
                }
                report = summarize(rows)
                results.append(brief(report))
                if j in (0, len(GROUPS) - 1):
                    print(
                        s,
                        fallback,
                        j,
                        results[-1],
                        {k: rows[k] for k in updates if prior[k] != rows[k]},
                        change(prior, rows),
                    )
            if len(results) != len(GROUPS):
                raise ValueError("Incomplete group audit")
            print("min/median/max", np.percentile(results, [0, 50, 100], axis=0))


if __name__ == "__main__":
    path = Path("normal_parts_split_comparison.json.xz")
    baseline = read(Path("normal_parts_density_live.json.xz"))
    changes = (
        collect(*map(Path, sys.argv[1:]), baseline) if len(sys.argv) > 1 else read(path)
    )
    audit(baseline, changes)
    if len(sys.argv) > 1:
        with lzma.open(path, "xt") as f:
            json.dump(changes, f)

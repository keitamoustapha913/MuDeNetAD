"""Recount updated mask intersections from checked sparse changes to the twelve fits."""

import json
import lzma
import sys
from contextlib import ExitStack
from itertools import combinations
from pathlib import Path

import numpy as np

from localization_metrics import load_mask

from .agreement_inspector import STARTS
from .agreement_stability import estimate
from .data import read as image
from .proposal_bound import counts
from .substance_results import read, summarize
from .warning_cache import paths, score, unpack

SEEDS = STARTS + tuple(s + 1000 for s in STARTS)


def joint(masks, truth):
    code = sum(np.int32(m) << i for i, m in enumerate(masks))
    hist = np.bincount((code + 4096 * np.int32(truth)).ravel(), minlength=8192).reshape(
        2, 4096
    )
    ids = np.flatnonzero(hist.sum(0))
    return [ids.tolist(), *hist[:, ids].tolist()]


def collect(reference, root, main, extra, second, folder, seeds=SEEDS):
    edits = {s: read(folder / f"guard_{s}.json.xz") for s in seeds}
    changed = set().union(*(row.keys() for row in edits.values()))
    updates = {}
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
            packed = [f.read((int(np.prod(shape)) + 7) // 8) for f in streams]
            if key not in changed:
                continue
            masks = [unpack(b, shape) for b in packed]
            truth = (
                load_mask(root, path.parent.name, path, shape)
                if path.parent.name != "good"
                else np.zeros(shape, bool)
            )
            if joint(masks, truth) != reference[key]:
                raise ValueError("Unmatched original masks")
            for i, s in enumerate(SEEDS):
                if key not in edits.get(s, {}):
                    continue
                old, new, delta = edits[s][key]
                if old != score(masks[i], truth):
                    raise ValueError("Incorrect prior")
                masks[i] ^= unpack(bytes.fromhex(delta), shape)
                if new != score(masks[i], truth):
                    raise ValueError("Incorrect edit")
            updates[key] = joint(masks, truth)
        if any(f.read(1) for f in streams) or updates.keys() != changed:
            raise ValueError("Unmatched photos")
    return {"seeds": list(seeds), "updates": updates}


def compare(reference, record):
    updates = record["updates"]
    if tuple(record["seeds"]) != SEEDS or not updates.keys() <= reference.keys():
        raise ValueError("Incomplete fits")
    for k, item in updates.items():
        if not np.array_equal(
            np.sum(np.asarray(item)[1:], axis=1),
            np.sum(np.asarray(reference[k])[1:], axis=1),
        ):
            raise ValueError("Changed truth or image size")
    groups = np.array(list(combinations(range(12), 6)))
    original = {k: estimate(v, groups) for k, v in reference.items()}
    revised = original | {k: estimate(v, groups) for k, v in updates.items()}
    for i, s in enumerate(SEEDS):

        def individual(data, i=i):
            rows = {}
            for k, v in data.items():
                t, h, p = counts(v)
                rows[k] = [int(t), int(h[i]), int(p[i])]
            return summarize(rows)

        print(
            s, *(brief(individual(data)) for data in (reference, reference | updates))
        )
    reports = []
    for rows in (original, revised):
        series = [
            summarize({k: v[j].tolist() for k, v in rows.items()})
            for j in range(len(groups))
        ]
        reports.append(series)
        print("first/fresh", brief(series[0]), brief(series[-1]))
    for name in ("logical_anomalies", "structural_anomalies", "combined"):
        a, b = [np.array([r[name]["dice"] for r in series]) for series in reports]
        print(
            name,
            "improved/equal/worse",
            sum(b > a),
            sum(b == a),
            sum(b < a),
            "median",
            np.median(a),
            np.median(b),
            "passes",
            sum(r[name]["passed"] for r in reports[1]),
        )
    return reports


def brief(r):
    a = r["structural_anomalies"]
    return [
        *(
            round(r[k]["dice"], 3)
            for k in ("logical_anomalies", "structural_anomalies", "combined")
        ),
        round(a["mean"], 3),
        a["misses"],
        r["clean"],
    ]


if __name__ == "__main__":
    ref = read(Path("normal_parts_twelve_votes.json.xz"))
    path = Path("normal_parts_independent_updates.json.xz")
    if len(sys.argv) > 1:
        record = collect(ref, *map(Path, sys.argv[1:]))
        with lzma.open(path, "xt") as f:
            json.dump(record, f)
    else:
        record = read(path)
    compare(ref, record)

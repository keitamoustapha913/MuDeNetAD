"""Audit logical repair across the 924 overlapping six-model combinations."""

from pathlib import Path

import numpy as np

from .agreement_stability import estimate
from .attachment_extent_results import paired
from .branch_results import recount
from .core_results import GROUPS, baseline, update
from .filament_results import replay
from .substance_results import read, summarize


def groups(seed):
    ref, branches, prior, _ = baseline(seed)
    revised = update(
        ref, prior, read(Path(f"normal_parts_core_local_{seed}.json.xz"))["data"], 0
    )
    rows = {
        k: recount(v, branches[k], GROUPS, None)
        if k in branches
        else estimate(v, GROUPS)
        for k, v in ref.items()
    }
    for k, edits in revised.items():
        for ids, counts in edits:
            rows[k][ids] = counts
    saved = read(Path("normal_parts_filament.json.xz"))["screw_bag"]
    for i in range(len(GROUPS)):
        yield replay({k: v[i].tolist() for k, v in rows.items()}, saved, "confident")


def metrics(rows):
    report = summarize(rows)
    logical = report["logical_anomalies"]
    return np.array(
        [
            logical["dice"],
            logical["mean"],
            logical["misses"],
            report["structural_anomalies"]["dice"],
            report["combined"]["dice"],
            report["clean"],
        ]
    )


def compare(seed, records):
    base = list(groups(seed))
    previous = np.stack([metrics(x) for x in base])
    for a, b in [("42", "7"), ("13", "31")]:
        if not {a, b} <= records.keys():
            continue
        revised = [paired(x, records[a], records[b]) for x in base]
        current = np.stack([metrics(x) for x in revised])
        changes = {
            k: sum(rows[k] != old[k] for rows, old in zip(revised, base, strict=True))
            for k in base[0]
        }
        print(seed, a, b, {k: v for k, v in changes.items() if v})
        print(
            "min median max change",
            np.round(np.percentile(current - previous, [0, 50, 100], axis=0), 5),
        )
        print(
            "no logical misses",
            int(sum(previous[:, 2] == 0)),
            int(sum(current[:, 2] == 0)),
        )
        print(
            "logical gains/losses",
            int(sum(current[:, 0] > previous[:, 0])),
            int(sum(current[:, 0] < previous[:, 0])),
        )
        print(
            "structural passes",
            int(sum(previous[:, 3] > 85)),
            int(sum(current[:, 3] > 85)),
        )


if __name__ == "__main__":
    records = read(Path("normal_parts_attachment_extent.json.xz"))
    for seed in [42, 1042]:
        compare(seed, records)

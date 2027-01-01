"""Recount the five-product joint results using verified aggregate and per-image deltas."""

import json
import sys
from copy import deepcopy
from pathlib import Path

import numpy as np

from boundary_joint_report import combine, summarize
from curved_consensus_audit import records
from normal_parts.live_evaluate import TARGETS, report
from surface_transfer_vote_report import compare


def change(groups, before, after):
    n, h, p = before
    actual, hit, area = after
    if n != actual or not 0 <= hit <= min(actual, area):
        raise ValueError("Inconsistent update")
    for group in ("structural_anomalies", "combined"):
        row = groups[group]
        row[1] += hit - h
        row[2] += area - p
        row[4] += int(hit > 0) - int(h > 0)
        if n:
            row[5] += (200 * hit / (n + area) - 200 * h / (n + p)) / row[3]
        else:
            row[7] += int(area > 0) - int(p > 0)


def totals(groups):
    return {k: combine([g[k] for g in groups.values()]) for k in TARGETS}


def verify(groups, expected):
    for k, (pooled, mean, missed, _, alarms) in totals(groups).items():
        count = sum(g[k][3] for g in groups.values())
        if not np.allclose(
            [pooled, mean, count - missed, alarms], expected[k], atol=1e-8, rtol=0
        ):
            raise ValueError("Reference mismatch")


def load(tag):
    return list(map(json.loads, Path(tag + ".txt").read_text().splitlines()))


def baseline():
    old = records(42)
    rows = [
        row
        for tag in ("first", "boxes", "bags")
        for row in load("boundary_joint_" + tag)
        if row[0] == 42 and row[2] == 42
    ]
    list(summarize(rows, report(old)["products"]))
    groups = {p: d["trim95"] for _, p, _, d in rows}
    changes = {
        k: (scores, d)
        for seed, k, _, scores, d in load("joint_conflict_results")
        if seed == 42
    }
    verify(groups, changes["joint"][0])
    for key, (before, after) in changes["last"][1].items():
        p, k = key.split("/", 1)
        if before[0] != old[p][k][0]:
            raise ValueError("Reference annotation changed")
        change(groups[p], before, after)
    verify(groups, changes["last"][0])
    return groups, old


def audit(root):
    base, old = baseline()
    product = root.name
    previous = next(
        row for row in load("curved_consensus_results") if row[0] == product
    )
    updates = {k: v["agreement"] for k, v in previous[-1].items() if v["agreement"][2]}
    variants = {"previous": updates}
    for label, mode, seed, updates, *_ in compare(root):
        if seed == 42 and mode != "prior":
            variants[label + "_" + mode] = updates
    for name, updates in variants.items():
        groups = deepcopy(base)
        for k, after in updates.items():
            before = old[product][k]
            if before[2] or k.split("/")[0] not in ("structural_anomalies", "good"):
                raise ValueError("Expected empty physical or healthy record")
            change(groups[product], before, after)
        results = totals(groups)
        if name == "previous":
            reference = next(
                r
                for r in load("curved_consensus_scores")
                if r[:2] == ["joint42_42", "agreement"]
            )
            for k, values in zip(
                ("structural_anomalies", "combined"), reference[-2:], strict=True
            ):
                a, b, m, _, f = results[k]
                if not np.allclose(
                    [a, b, sum(g[k][3] for g in groups.values()) - m, f],
                    values,
                    atol=1e-8,
                    rtol=0,
                ):
                    raise ValueError("Previous agreement changed")
        passed = sum(
            200 * g[k][1] > target * (g[k][0] + g[k][2])
            for g in groups.values()
            for k, target in TARGETS.items()
        )
        yield [
            name,
            passed,
            totals({product: groups[product]})["structural_anomalies"],
            results,
        ]


if __name__ == "__main__":
    for row in audit(Path(sys.argv[1])):
        print(json.dumps(row, allow_nan=False))

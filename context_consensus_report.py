"""Audit agreement before and after healthy calibration."""

import numpy as np

from context_confirm_report import data as reference
from context_consensus import confirmed
from context_rescue_report import combined_tables
from context_weave_transfer_report import load, source
from normal_parts.live_evaluate import report


def data(fresh=False):
    original = source()
    old = reference()
    prefix = "context_consensus_fresh" if fresh else "context_consensus"
    archive = dict(load(f"{prefix}_{i}.txt") for i in range(5))
    if archive.keys() != original.keys():
        raise ValueError("Incomplete coverage")
    for p, runs in archive.items():
        ref = original[p]
        defects = {k for k, (n, _, a) in ref.items() if n and not a}
        if len(runs) != 2:
            raise ValueError("Expected two independent fits")
        for i, rows in enumerate(runs):
            if {k for k, (hits, _) in rows.items() if hits} != defects:
                raise ValueError("Missing hit counts")
            before = old[p][i * 2]
            expected = {
                k: [a for a in parts if a[0] > 1]
                for k, parts in before.items()
                if any(a[0] > 1 for a in parts)
            }
            if not fresh and expected.keys() != {
                k for k, (_, parts) in rows.items() if any(a[0] == 4 for a in parts)
            }:
                raise ValueError("Different four-way votes")
            for k, (hits, parts) in rows.items():
                n, _, a = ref[k]
                if a or (
                    n
                    and (
                        len(hits) != 5
                        or not 0 <= hits[-1] <= 4
                        or any(not 0 <= v <= n for v in hits[:4])
                    )
                ):
                    raise ValueError("Invalid source")
                for votes, total, z, (size, h, area) in parts:
                    if not (
                        votes in (2, 3, 4)
                        and total >= 1
                        and len(z) == 7
                        and np.isfinite([total, *z]).all()
                        and min(z) >= 0
                        and n == size
                        and 0 <= h <= min(area, n)
                    ):
                        raise ValueError("Invalid component")
                if fresh:
                    continue
                for (_, total, z, d), (prev, peaks, counts) in zip(
                    [a for a in parts if a[0] == 4], expected.get(k, []), strict=True
                ):
                    if d != counts or not np.allclose(
                        [total, *z[:2]], [prev, *peaks], atol=1e-6
                    ):
                        raise ValueError("Failed to reproduce reference")
    return archive


def recount(prior, archive, index, minimum, method):
    updated = {p: t.copy() for p, t in prior.items()}
    for p, runs in archive.items():
        for key, (_, parts) in runs[index].items():
            if prior[p][key][2]:
                continue
            keep = [d for votes, _, z, d in parts if votes >= minimum and method(z) > 1]
            if keep:
                updated[p][key] = [
                    keep[0][0],
                    sum(d[1] for d in keep),
                    sum(d[2] for d in keep),
                ]
    return report(updated)


def paired(prior, archive, index):
    updated = {p: t.copy() for p, t in prior.items()}
    for p, runs in archive.items():

        def accepted(rows, p=p):
            return {
                k: [d for n, _, z, d in parts if confirmed(n, z)]
                for k, (_, parts) in rows.items()
                if not prior[p][k][2]
            }

        first = accepted(runs[index])
        second = accepted(runs[1 - index])
        for k, parts in first.items():
            if parts and second.get(k):
                updated[p][k] = [
                    parts[0][0],
                    sum(d[1] for d in parts),
                    sum(d[2] for d in parts),
                ]
    return report(updated)


METHODS = {
    "two_of_four": lambda z: sorted(z[:4])[-2],
    "distance": lambda z: 2,
    "first_pair": lambda z: min(z[:2]),
    "second_pair": lambda z: min(z[2:4]),
    "peak": lambda z: z[4],
    "mean": lambda z: z[5],
    "rms": lambda z: z[6],
}

if __name__ == "__main__":
    prior = combined_tables()
    archive = data()
    for p, runs in archive.items():
        for k, (hits, _) in runs[0].items():
            if hits and (max(hits) or max(runs[1][k][0])):
                print(p, k, hits, runs[1][k][0])
    for minimum in (4, 3, 2):
        for name, method in METHODS.items():
            summary = []
            for i in (0, 1):
                stats = recount(prior, archive, i, minimum, method)
                s = stats["all"]["structural_anomalies"]
                summary.append(
                    (
                        s["overlap"],
                        s["healthy_alarms"],
                        stats["passed"],
                        round(s["pooled"], 4),
                        round(s["mean"], 4),
                    )
                )
            print(minimum, name, *summary)

    for fresh in (False, True):
        archive = data(fresh)
        for i in (0, 1):
            stats = paired(prior, archive, i)
            s = stats["all"]["structural_anomalies"]
            print(
                "paired",
                fresh,
                i,
                s["overlap"],
                s["healthy_alarms"],
                stats["passed"],
                s["pooled"],
                s["mean"],
            )

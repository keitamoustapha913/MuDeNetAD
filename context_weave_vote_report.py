"""Compare spatial routing without exposing truth to the routing decision."""

import numpy as np

from context_weave_transfer_report import differences, load, proposals, source
from context_weave_vote import policy
from normal_parts.live_evaluate import report


def measure(row, method):
    counts, truth = np.asarray(row)
    if counts.shape != (8,) or (truth < 0).any() or (truth > counts).any():
        raise ValueError("Invalid intersection counts")
    selected = policy(counts, method)
    return [int(truth.sum()), int(truth[selected].sum()), int(counts[selected].sum())]


def verify(records, original, offers):
    if records.keys() != original.keys() or original.keys() != offers.keys():
        raise ValueError("Different collections")
    for p, rows in records.items():
        (_, a), (_, b) = offers[p]
        if rows.keys() != a.keys() & b.keys():
            raise ValueError("Missing or unexpected intersection")
        for k, row in rows.items():
            n, h = np.asarray(row)
            for bit, ref in zip((1, 2, 4), (original[p], a, b), strict=True):
                keep = (np.arange(8) & bit) > 0
                if [h.sum(), h[keep].sum(), n[keep].sum()] != ref[k]:
                    raise ValueError("Different proposal counts")


def results():
    original = source()
    records = dict(load(f"context_weave_overlap_{i}.txt") for i in range(5))
    verify(records, original, proposals())
    for method in (
        "original",
        "replace",
        "pair",
        "guard",
        "majority",
        "trim",
        "compact",
        "contained",
        "extend",
    ):
        updated = {
            p: t | {k: measure(row, method) for k, row in records[p].items()}
            for p, t in original.items()
        }
        totals = report(updated)
        for p, groups in (totals["products"] | {"all": totals["all"]}).items():
            changes = [
                differences(original[k], updated[k])
                for k in original
                if k == p or p == "all"
            ]
            s = groups["structural_anomalies"]
            yield (
                method,
                p,
                *map(int, np.sum(changes, 0)),
                s["overlap"],
                *[
                    round(x, 5)
                    for x in (
                        s["pooled"],
                        s["mean"],
                        groups["logical_anomalies"]["pooled"],
                        groups["combined"]["pooled"],
                    )
                ],
            )


if __name__ == "__main__":
    for row in results():
        print(*row)

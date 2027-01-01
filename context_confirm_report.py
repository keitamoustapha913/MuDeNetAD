"""Combine independent empty-mask checks and compare their controls."""

import numpy as np

from context_annulus_report import records
from context_confirm import accept
from context_rescue_report import combined_tables
from context_weave_transfer_report import load
from normal_parts.live_evaluate import report


def data():
    source, peer, ring = records()
    archive = dict(load(f"context_confirm_{i}.txt") for i in range(5))
    if archive.keys() != source.keys():
        raise ValueError("Missing collections")
    for p, runs in archive.items():
        if len(runs) != 3 or runs[0].keys() != ring[p].keys():
            raise ValueError("Missing runs or proposals")
        for i, rows in enumerate(runs):
            for key, parts in rows.items():
                n, _, a = source[p][key]
                if a or not parts or sum(part[2][1] for part in parts) > n:
                    raise ValueError("Invalid proposal source")
                for total, peaks, (size, hits, area) in parts:
                    scores = np.array([total, *peaks])
                    if (
                        size != n
                        or not 0 <= hits <= min(n, area)
                        or scores.shape != (3,)
                        or not np.isfinite(scores).all()
                        or scores.min() < 0
                    ):
                        raise ValueError("Invalid measurement")
                if i == 0:
                    for part, previous, context in zip(
                        parts, peer[p][0][key], ring[p][key], strict=True
                    ):
                        if (
                            part[2] != previous[1]
                            or not np.isclose(part[0], previous[0][2])
                            or not np.allclose(
                                part[1], np.asarray(context)[:2, 1, 2], atol=6e-6
                            )
                        ):
                            raise ValueError("Primary run changed")
    return archive


def apply(prior, archive, index, method):
    updated = {p: t.copy() for p, t in prior.items()}
    changed = []
    for p, runs in archive.items():
        for key, parts in runs[index].items():
            if prior[p][key][2]:
                continue
            keep = []
            for total, peaks, counts in parts:
                if method == "distance":
                    ok = total > 1
                elif method == "prediction":
                    ok = min(peaks) > 1
                elif method == "joint":
                    ok = accept(total, peaks)
                else:
                    raise ValueError(method)
                if ok:
                    keep.append(counts)
            if keep:
                updated[p][key] = [
                    keep[0][0],
                    sum(d[1] for d in keep),
                    sum(d[2] for d in keep),
                ]
                changed.append((p, key))
    return report(updated), changed


if __name__ == "__main__":
    prior = combined_tables()
    archive = data()
    for i in range(3):
        for method in ("distance", "prediction", "joint"):
            stats, changed = apply(prior, archive, i, method)
            s = stats["all"]["structural_anomalies"]
            print(
                i,
                method,
                s["overlap"],
                s["healthy_alarms"],
                s["pooled"],
                s["mean"],
                stats["all"]["combined"]["pooled"],
                stats["passed"],
                changed[:3],
            )

"""Recount independent calibration controls over previously empty predictions."""

import numpy as np

from context_weave_transfer_report import load, source
from normal_parts.live_evaluate import report


def select(rows, indices, method, mask):
    if method < 4:
        keep = [a for a in rows if a[0][method] > 1]
    else:
        keep = rows if indices[method - 4] > 1 else []
    if not keep:
        return None
    return [
        keep[0][mask][0],
        sum(d[mask][1] for d in keep),
        sum(d[mask][2] for d in keep),
    ]


def data():
    prior = source()
    records = {}
    for i in range(5):
        p, _, rows = load(f"context_peer_{i}.txt")
        name, indices = load(f"context_peer_site_{i}.txt")
        if p != name or indices.keys() != rows.keys():
            raise ValueError("Incomplete proposals")
        for key, regions in rows.items():
            n, h, a = prior[p][key]
            if h or a or not np.isfinite(indices[key]).all():
                raise ValueError("Invalid source")
            for scores, (size, hits, area), (m, g, b) in regions:
                if (
                    n != size
                    or n != m
                    or not 0 <= g <= hits <= n
                    or not 0 <= b - g <= area - hits
                    or not np.isfinite(scores).all()
                ):
                    raise ValueError("Invalid support")
        records[p] = rows, indices
    if records.keys() != prior.keys():
        raise ValueError("Incomplete collection")
    return prior, records


def dominance(records):
    candidates = []
    for product, (rows, indices) in records.items():
        for key, regions in rows.items():
            for scores, (_, hits, _), _ in regions:
                values = np.asarray([*scores, *indices[key]])
                if values.shape != (8,) or not np.isfinite(values).all():
                    raise ValueError("Invalid features")
                candidates.append((product, key, hits, values))
    for p, k, h, target in candidates:
        if h:
            higher = sorted(
                {
                    (name, key)
                    for name, key, _, v in candidates
                    if key.startswith("good/") and np.all(v > target)
                }
            )
            yield p, k, higher


def results():
    prior, records = data()
    for j, method in enumerate(
        (
            "mean",
            "near_mean",
            "sum",
            "near_sum",
            "initial",
            "global",
            "site",
            "near_site",
        )
    ):
        for mask in (1, 2):
            updated = {p: t.copy() for p, t in prior.items()}
            changes = []
            for p, (rows, indices) in records.items():
                for key, entry in rows.items():
                    d = select(entry, indices[key], j, mask)
                    if d:
                        updated[p][key] = d
                        changes.append((p, key, d))
            stats = report(updated)
            s = stats["all"]["structural_anomalies"]
            yield (
                method,
                mask,
                s["overlap"],
                s["healthy_alarms"],
                s["pooled"],
                s["mean"],
                stats["passed"],
                changes,
            )


if __name__ == "__main__":
    for *values, changes in results():
        print(*values, [(p, k, d) for p, k, d in changes if d[0]])

    for result in dominance(data()[1]):
        print("Dominating healthy photos", result)

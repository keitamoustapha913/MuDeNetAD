"""Evaluate prediction errors at the same sites in held-out healthy images."""

import numpy as np

from context_peer_report import data, load
from normal_parts.live_evaluate import report


def records():
    prior, regions = data()
    tables = dict(load(f"context_annulus_{i}.txt") for i in range(5))
    if regions.keys() != tables.keys():
        raise ValueError("Incomplete coverage")
    for p, rows in tables.items():
        ref = regions[p][0]
        if rows.keys() != ref.keys():
            raise ValueError("Missing regions")
        for key, z in rows.items():
            a = np.asarray(z)
            if (
                a.shape != (len(ref[key]), 4, 2, 4)
                or not np.isfinite(a).all()
                or (a < 0).any()
            ):
                raise ValueError("Invalid prediction scores")
    return prior, regions, tables


def results():
    prior, regions, tables = records()
    for radius, indices in (("near", [0, 1]), ("far", [2, 3]), ("both", [0, 1, 2, 3])):
        for j, agg in enumerate(("mean", "peak")):
            for i, channel in enumerate(("raw", "normalized", "largest", "scale")):
                updated = {p: t.copy() for p, t in prior.items()}
                changed = []
                for p, rows in tables.items():
                    for k, values in rows.items():
                        use = np.asarray(values)[:, indices, j, i].min(axis=1) > 1
                        parts = [
                            entry[1]
                            for flag, entry in zip(use, regions[p][0][k], strict=True)
                            if flag
                        ]
                        if parts:
                            updated[p][k] = [
                                parts[0][0],
                                sum(d[1] for d in parts),
                                sum(d[2] for d in parts),
                            ]
                            changed.append((p, k))
                stats = report(updated)
                s = stats["all"]["structural_anomalies"]
                yield (
                    radius,
                    agg,
                    channel,
                    s["overlap"],
                    s["healthy_alarms"],
                    s["pooled"],
                    stats["passed"],
                    changed,
                )


if __name__ == "__main__":
    for *row, keys in results():
        print(*row, len(keys))

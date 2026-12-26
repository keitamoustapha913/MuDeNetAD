"""Estimate run weights from mask agreement within each unseen photograph."""

from pathlib import Path

import numpy as np

from .detail_progress import comparison
from .start_votes import STARTS, evaluate, read, summarize


def grid(n):
    return ((np.arange(1 << n)[:, None] >> np.arange(n)) & 1).astype(float)


def decisions(areas, n=6):
    bits = grid(n)
    shared = bits.T @ (areas[:, None] * bits)
    size = shared.diagonal()
    union = size[:, None] + size[None, :] - shared
    iou = np.divide(shared, union, out=np.ones_like(union), where=union > 0)
    k = bits.sum(1)
    for mode, weight in (
        ("average", iou.mean(1)),
        ("median", np.median(iou, axis=1)),
        ("central", iou.max(1) + iou.mean(1)),
    ):
        if weight.sum() == 0:
            weight = np.ones(n)
        support = bits @ weight
        for threshold in (0.4, 0.45, 0.5, 0.55, 0.6):
            enough = support >= weight.sum() * threshold - 1e-8
            yield f"{mode}_{threshold}", enough
            yield f"tie_{mode}_{threshold}", (k > n / 2) | ((k == n / 2) & enough)


def analysis(data):
    results = {}
    for k, item in data.items():
        hist = np.asarray(item)
        for name, keep in decisions(hist.sum(0)):
            results.setdefault(name, {})[k] = [
                int(hist[1].sum()),
                int(hist[1, keep].sum()),
                int(hist[:, keep].sum()),
            ]
    return results


if __name__ == "__main__":
    data = read(Path("normal_parts_detail_votes.json.xz"))
    evaluate(data, comparison(Path("."))[0], (*STARTS, "17", "23"))
    for name, rows in analysis(data).items():
        r = summarize(rows)
        print(
            name,
            *[
                round(r[key]["dice"], 3)
                for key in ("logical_anomalies", "combined", "structural_anomalies")
            ],
            round(r["structural_anomalies"]["mean"], 2),
            r["logical_anomalies"]["misses"],
            r["structural_anomalies"]["misses"],
            r["clean"],
        )

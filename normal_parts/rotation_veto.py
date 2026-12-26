"""Ask for independent novelty before admitting a weakly supported region."""

import sys
from itertools import combinations
from pathlib import Path

import numpy as np

from .rotation_results import factors
from .substance_results import read, summarize


def decide(item, groups, rows, level, quorum):
    ids, negative, positive = np.asarray(item)
    bits = ((ids[:, None] >> np.arange(12)) & 1).astype(float)
    areas = negative + positive
    shared = bits.T @ (areas[:, None] * bits)
    size = shared.diagonal()
    union = size[:, None] + size[None, :] - shared
    iou = np.divide(shared, union, out=np.ones_like(union), where=union > 0)
    local = iou[groups[:, :, None], groups[:, None, :]]
    weights = np.median(local, axis=2)
    weights[weights.sum(1) == 0] = 1.0
    rarity = factors(rows, level, "favor")[groups]
    # An unconfirmed proposal contributes a negative vote. Keep all original
    # weights in the denominator to avoid amplifying isolated minority masks.
    eligible = (rarity > 1) | ((local >= 0.5).sum(2) >= quorum)
    support = np.einsum("ijk,jk->ij", bits[:, groups], weights * eligible)
    keep = support >= 0.4 * weights.sum(1) - 1e-8
    return np.stack(
        (np.full(len(groups), positive.sum()), positive @ keep, areas @ keep), axis=1
    )


if __name__ == "__main__":
    data = read(Path("normal_parts_twelve_votes.json.xz"))
    groups = (
        np.array(list(combinations(range(12), 6)))
        if len(sys.argv) > 1
        else np.arange(12).reshape(2, 6)
    )
    for s in (42, 7, 13):
        record = read(Path(f"normal_parts_rotation_memory_{s}.json.xz"))
        for level in range(3):
            for quorum in (4, 5, 6):
                rows = {
                    k: decide(v, groups, record["images"][k], level, quorum)
                    for k, v in data.items()
                }
                reports = [
                    summarize({k: v[j].tolist() for k, v in rows.items()})
                    for j in range(len(groups))
                ]
                scores = [r["structural_anomalies"]["dice"] for r in reports]
                print(
                    s,
                    level,
                    quorum,
                    *np.round(
                        [
                            scores[0],
                            scores[-1],
                            np.median(scores),
                            min(r["logical_anomalies"]["dice"] for r in reports),
                        ],
                        3,
                    ),
                    sum(x > 85 for x in scores),
                    *[
                        (r["clean"], r["structural_anomalies"]["misses"])
                        for r in (reports[0], reports[-1])
                    ],
                )

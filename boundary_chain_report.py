"""Recount growth decisions on the refitted review chain."""

import json
from pathlib import Path

import numpy as np
import torch

from boundary_chain import SEEDS
from boundary_strip import bounded
from boundary_strip_report import changes
from boundary_support_vote import distribution, permit, train
from context_rescue_report import combined_tables
from normal_parts.live_evaluate import report


def data():
    before = combined_tables()
    rows = dict(
        json.loads(Path(f"boundary_chain_{i}.txt").read_text()) for i in range(5)
    )
    if rows.keys() != before.keys():
        raise ValueError("Missing collection")
    for p, r in rows.items():
        if r.keys() != {k for k, d in before[p].items() if d[2]}:
            raise ValueError("Missing outline")
        for key, bins in r.items():
            n, h, _ = before[p][key]
            v = np.asarray(bins)
            if (
                v.shape != (2, 15)
                or not np.issubdtype(v.dtype, np.integer)
                or (v < 0).any()
                or (v[1] > v[0]).any()
                or v[1].sum() > n - h
            ):
                raise ValueError("Invalid exterior counts")
    return before, rows


def edited(before, rows, minimum, *, seed=None, model=None, limit=0.5, cap=True):
    out = {p: t.copy() for p, t in before.items()}
    for p, r in rows.items():
        for key, (total, hits) in r.items():
            n, h, a = before[p][key]
            if seed is None:
                groups = distribution(total)
                extra = sum(groups[minimum - 1 :])
                correct = sum(distribution(hits)[minimum - 1 :])
                if model is not None and not permit(model, a, groups, minimum, limit):
                    continue
            else:
                bit = 1 << SEEDS.index(seed)
                extra, correct = [
                    sum(v for j, v in enumerate(hist, 1) if j & bit)
                    for hist in (total, hits)
                ]
            if not cap or bounded(a, a + extra):
                out[p][key] = [n, h + correct, a + extra]
    return out


def gate(seed):
    return train(
        json.loads(Path(f"boundary_support_vote_{seed}.txt").read_text()), seed
    )


def results(before, rows):
    yield "prior", before
    for s in SEEDS:
        yield f"single_{s}", edited(before, rows, 1, seed=s)
    nets = {s: gate(s) for s in (42, 7)}
    for minimum in range(1, 5):
        yield f"raw_{minimum}", edited(before, rows, minimum, cap=False)
        yield f"cap_{minimum}", edited(before, rows, minimum)
        for seed, model in nets.items():
            for limit in (0.5, 0.9):
                yield (
                    f"net_{seed}_{limit}_{minimum}",
                    edited(before, rows, minimum, model=model, limit=limit, cap=False),
                )


if __name__ == "__main__":
    torch.set_num_threads(1)
    before, rows = data()
    for name, tables in results(before, rows):
        stats = report(tables)
        a = stats["all"]
        s = a["structural_anomalies"]
        pin = stats["products"]["pushpins"]["structural_anomalies"]
        print(
            name,
            *[
                round(x, 5)
                for x in (
                    a["logical_anomalies"]["pooled"],
                    s["pooled"],
                    s["mean"],
                    a["combined"]["pooled"],
                    pin["pooled"],
                    pin["mean"],
                )
            ],
            stats["passed"],
            changes(before, tables)[1:3],
            changes(before, tables, True)[-1],
        )


def growth_bands(items):
    """Count good and harmful unanimous expansions by relative size."""
    groups = {"small": [], "large": []}
    for a, n, h, groups_total, groups_hits in items:
        extra = groups_total[3]
        if extra:
            delta = 200 * (h + groups_hits[3]) / (n + a + extra) - 200 * h / (n + a)
            groups["small" if bounded(a, a + extra) else "large"].append(delta)
    return {
        k: [
            len(v),
            sum(x > 0 for x in v),
            sum(x < 0 for x in v),
            round(sum(v) / len(v), 4) if v else None,
        ]
        for k, v in groups.items()
    }


def physical(before, rows):
    for p, r in rows.items():
        for k, (total, hits) in r.items():
            n, h, a = before[p][k]
            if k.startswith("structural_anomalies/"):
                yield a, n, h, distribution(total), distribution(hits)


if __name__ == "__main__":
    for seed in (42, 7):
        print(
            "simulated",
            seed,
            growth_bands(
                json.loads(Path(f"boundary_support_vote_{seed}.txt").read_text())
            ),
        )
    print("physical", growth_bands(physical(before, rows)))

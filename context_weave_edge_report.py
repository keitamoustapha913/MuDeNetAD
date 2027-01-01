"""Audit fine-grained trimming using votes from the other products' models."""

import numpy as np

from context_weave_transfer_report import differences, load, proposals, source
from context_weave_vote_report import measure, verify
from normal_parts.live_evaluate import report


def checked(original, hist, rows):
    wanted = {}
    for key, v in hist.items():
        _, h, p = measure(v, "trim")
        _, old_h, old_p = original[key]
        if old_p != p:
            wanted[key] = (old_p - p, old_h - h)
    if rows.keys() != wanted.keys():
        raise ValueError("Incomplete trim coverage")
    for key, values in rows.items():
        bins = np.asarray(values)
        if (
            bins.shape != (4, 2, 5)
            or not np.issubdtype(bins.dtype, np.integer)
            or (bins < 0).any()
            or (bins[:, 1] > bins[:, 0]).any()
            or not (bins.sum(-1) == wanted[key]).all()
        ):
            raise ValueError("Invalid trim counts")


def update(before, rows, model, cut):
    result = before.copy()
    for key, values in rows.items():
        n, h, p = before[key]
        removed, lost = values[model]
        result[key] = [n, h - sum(lost[:cut]), p - sum(removed[:cut])]
    return result


def data():
    original = source()
    hist = dict(load(f"context_weave_overlap_{i}.txt") for i in range(5))
    records = dict(load(f"context_weave_edge_{i}.txt") for i in range(5))
    verify(hist, original, proposals())
    if records.keys() != original.keys():
        raise ValueError("Incomplete collections")
    for p, rows in records.items():
        checked(original[p], hist[p], rows)
    return original, records


def results():
    original, records = data()
    for model, name in enumerate(("42", "7", "mean", "both")):
        for cut, limit in enumerate((0, 0.01, 0.05, 0.2, 0.5, 1)):
            tables = {p: update(t, records[p], model, cut) for p, t in original.items()}
            scores = report(tables)
            for p, groups in (scores["products"] | {"all": scores["all"]}).items():
                s = groups["structural_anomalies"]
                delta = [
                    differences(original[k], tables[k])
                    for k in original
                    if k == p or p == "all"
                ]
                yield (
                    name,
                    limit,
                    p,
                    *map(int, np.sum(delta, axis=0)),
                    s["overlap"],
                    s["correct_pixels"],
                    s["predicted_pixels"],
                    *[
                        round(x, 5)
                        for x in (s["pooled"], s["mean"], groups["combined"]["pooled"])
                    ],
                    scores["passed"],
                )


if __name__ == "__main__":
    for row in results():
        print(*row)

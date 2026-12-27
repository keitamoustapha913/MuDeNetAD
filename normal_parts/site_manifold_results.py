"""Measure previously empty predictions recovered by component reconstruction."""

import sys
from pathlib import Path

import cv2 as cv

from .site_audit import check
from .site_manifold import POLICIES
from .site_rank_results import validate
from .site_retry_axis_results import audit, read
from .site_retry_axis_results import runs as prior


def fill(rows, record, mode):
    if record is None:
        return rows
    if (
        set(record)
        not in (set(POLICIES), {f"{r}_{n}" for r in (8, 10) for n in (1, 2, 3)})
        or not record[mode].keys() <= rows.keys()
    ):
        raise ValueError("Unexpected surface results")
    out = rows.copy()
    for k, v in record[mode].items():
        validate(v, rows[k][0])
        if not rows[k][2]:
            out[k] = v
    return out


def runs(verbose=False):
    data = read("site_manifold")
    selected = read("site_manifold_pair")
    others = read("site_manifold_other")
    voted = read("site_manifold_vote")
    if selected.keys() != others.keys() or selected.keys() != voted.keys():
        raise ValueError("Different ensemble collections")
    for n, (best, gaps, by_seed) in selected.items():
        if (
            str(best) != max(gaps, key=gaps.get)
            or by_seed[str(best)] != data[str(best)][n]
        ):
            raise ValueError("Inconsistent healthy selection")
    base = prior()
    if data.keys() != base.keys():
        raise ValueError("Different training starts")
    result = {}
    for s, (d, a) in base.items():
        if data[s].keys() != d.keys():
            raise ValueError("Different collections")
        if selected.keys() != {n for n, rec in data[s].items() if rec is not None}:
            raise ValueError("Different selected centers")
        trials = [(name, data[s], name) for name in POLICIES]
        for tag, group in [
            ("selected", {n: r[2][s] for n, r in selected.items()}),
            ("extra", {n: r[{"42": "13", "7": "31"}[s]] for n, r in others.items()}),
        ]:
            for mode in POLICIES:
                trials.append((tag + "_" + mode, group, mode))
        for tag in ("primary", "repeat"):
            for r in (8, 10):
                for count in (1, 2, 3):
                    mode = f"{r}_{count}"
                    trials.append(
                        (tag + "_" + mode, {n: v[tag] for n, v in voted.items()}, mode)
                    )
        for mode, group, key in trials:
            new = {n: fill(r, group.get(n), key) for n, r in d.items()}
            if verbose:
                for n, r in new.items():
                    changes = [(k, v) for k, v in r.items() if v != d[n][k]]
                    if changes:
                        print(s, mode, n, changes, flush=True)
                for n, g, row in audit(new):
                    if (n == "all" or data[s][n]) and (
                        g == "structural_anomalies" or mode == "primary_8_2"
                    ):
                        print(s, mode, n, g, row, flush=True)
            if mode == "primary_8_2":
                result[s] = (new, a)
    return result


if __name__ == "__main__":
    cv.setNumThreads(1)
    results = runs(True)
    if len(sys.argv) > 1:
        check(results, [Path(p) for p in sys.argv[1:]])

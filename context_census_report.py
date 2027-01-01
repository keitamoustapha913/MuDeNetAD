"""Recount missing inventory proposals, including collateral physical warnings."""

import numpy as np

from context_census import decisions, thresholds
from context_surplus_report import baseline, load, revise, summary


def prior(pair, seed, classifier):
    changes = load("context_surplus_roles.txt")[-1]
    return revise(
        baseline(pair, seed, classifier),
        {k: [1, d["neural_mixed"]] for k, d in changes.items()},
        0,
    )


def read_runs(tag=""):
    expected = None
    for s in (42, 7):
        raw, valid, rows = load(f"context_census_{tag}{s}.txt")
        target = np.array(raw)
        if expected is not None and not np.allclose(expected, target):
            raise ValueError("Inconsistent counts")
        expected = target
        valid = np.array(valid)
        limits = thresholds(valid, target)
        values = np.stack(list(rows.values()))
        if (
            values.shape[1:] != (2, 2)
            or not np.isfinite(values).all()
            or (values < 0).any()
        ):
            raise ValueError("Invalid estimates")
        yield s, limits, rows


def alerts(tag=""):
    votes = {}
    for seed, limits, rows in read_runs(tag):
        for key, value in rows.items():
            for kind, limit in zip(("minimum", "half"), limits, strict=True):
                for view, flags in decisions(np.asarray(value), limit).items():
                    for index, active in enumerate(flags):
                        group = votes.setdefault(
                            (kind, view, index), {42: set(), 7: set()}
                        )
                        if active:
                            group[seed].add(key)
    for (kind, view, index), by_seed in votes.items():
        yield kind, view, index, by_seed[42] & by_seed[7]


def results():
    _, _, table = load("moving_remainder_results.txt")
    if any(rows.keys() != table.keys() for _, _, rows in read_runs()):
        raise ValueError("Missing test photographs")
    options = list(alerts())
    for pair in ("13", "31"):
        for seed in (42, 7):
            for classifier in (42, 7):
                base = prior(pair, seed, classifier)
                if {k: d[0] for k, d in base.items()} != {
                    k: v[1][0] for k, v in table.items()
                }:
                    raise ValueError("Annotation mismatch")
                for kind, view, index, keys in options:
                    changes = {k: [1, table[k][1]] for k in keys}
                    for replace in (False, True):
                        new = revise(base, changes, 0, replace)
                        yield (
                            pair,
                            seed,
                            classifier,
                            kind,
                            view,
                            index,
                            replace,
                            summary(new),
                            sorted(k for k in keys if base[k] != new[k]),
                        )


def combine():
    _, _, table = load("moving_remainder_results.txt")
    if any(rows.keys() != table.keys() for _, _, rows in read_runs("ends_")):
        raise ValueError("Missing endpoint test photographs")

    def lookup(tag):
        return {
            (view, index): keys
            for kind, view, index, keys in alerts(tag)
            if kind == "half"
        }

    mass = lookup("")
    endpoints = lookup("ends_")
    for view in ("single", "mean", "stable"):
        a, b = endpoints[view, 0], endpoints[view, 1]
        m = mass[view, 0]
        for name, keys in {
            "start": a,
            "end": b,
            "both": a & b,
            "majority": (a & b) | (m & (a | b)),
            "all": m & a & b,
            "head_mass": a & m,
        }.items():
            yield view, name, {k: [1, table[k][1]] for k in keys}


def pairs():
    options = list(combine())
    for pair in ("13", "31"):
        for seed in (42, 7):
            for classifier in (42, 7):
                base = prior(pair, seed, classifier)
                for view, name, changes in options:
                    new = revise(base, changes, 0)
                    yield (
                        pair,
                        seed,
                        classifier,
                        view,
                        name,
                        summary(new),
                        sorted(k for k in changes if new[k] != base[k]),
                    )


if __name__ == "__main__":
    for seed, limits, _ in read_runs():
        print(seed, limits)
    for row in results():
        print(*row)
    for row in pairs():
        print(*row)

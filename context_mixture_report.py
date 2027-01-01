"""Audit complementary mixture and shortage decisions on archived predictions."""

import numpy as np

from context_census_report import read_runs
from context_census_review_report import load, prior, proposed, revise, summary


def baseline(pair, seed, classifier):
    b = prior(pair, seed, classifier)
    _, rows = proposed()
    changes = {
        k: [1, d]
        for k, (o, d) in rows.items()
        if d[2] and (not b[k][2] or (o and b[k][2] < d[2] / 2))
    }
    return revise(b, changes, 0, True)


def shortages():
    cutoff, _, _, _, data = load("context_census_review.txt")
    votes = {k: 0 for k in data}
    for _, limits, rows in read_runs():
        if rows.keys() != data.keys():
            raise ValueError("Incomplete estimates")
        for k, r in rows.items():
            votes[k] += int(np.asarray(r)[0, 0] < limits[1][0, 0])
    for n in (1, 2):
        yield (
            "low" + str(n),
            {
                k
                for k, (values, _) in data.items()
                if votes[k] >= n and (len(values) < 2 or values[1][0] <= cutoff)
            },
        )


def compare(options):
    _, _, table = load("moving_remainder_results.txt")
    for pair in ("13", "31"):
        for seed in (42, 7):
            for classifier in (42, 7):
                b = baseline(pair, seed, classifier)
                if {k: d[0] for k, d in b.items()} != {
                    k: v[1][0] for k, v in table.items()
                }:
                    raise ValueError("Different annotations")
                for name, keys in options.items():
                    new = revise(b, {k: [1, table[k][1]] for k in keys}, 0)
                    yield (
                        pair,
                        seed,
                        classifier,
                        name,
                        summary(new),
                        sorted(k for k in keys if b[k] != new[k]),
                    )


def options():
    total, members = load("context_mixture.txt")
    old = load("moving_balance_results.txt")[-1][-1]
    if total != len(load("moving_remainder_results.txt")[-1]) or set(members) != {
        f"{m}_{s}" for m in (0, 2, 4, 6) for s in (42, 7)
    }:
        raise ValueError("Incomplete fits")
    raw = {}
    trusted = {}
    for key, (info, rows) in members.items():
        margin, seed = map(int, key.split("_"))
        _, nt, nv, limit, floor = info
        if not (0 <= floor <= 1 and 0 <= nt <= 360 and 0 <= nv <= 60):
            raise ValueError("Invalid training summary")
        if any(
            not (a > limit and 0 <= b <= 1 and c in (0, 1)) for a, b, c in rows.values()
        ):
            raise ValueError("Invalid alert")
        chosen = {k for k, d in rows.items() if d[1] >= floor}
        if not margin:
            original = old[f"{seed}_0"]
            if set(rows) != set(original[-2]) or chosen != set(original[-1]):
                raise ValueError("Full crop did not reproduce")
        raw.setdefault(margin, []).append(set(rows))
        trusted.setdefault(margin, []).append(chosen)
    out = dict(shortages())
    for name, groups in (("raw", raw), ("trusted", trusted)):
        for margin, sets in groups.items():
            out[name + str(margin)] = set.intersection(*sets)
        out[name + "_all"] = set.intersection(*(out[name + str(m)] for m in groups))
    out["combined"] = out["raw_all"] | out["low1"]
    return out


def live(tag="live"):
    total, rows = load(f"context_mixture_{tag}.txt")
    table = load("moving_remainder_results.txt")[-1]
    if total != len(table):
        raise ValueError("Incomplete review")
    for k, (mix, shortage, counts) in rows.items():
        if not (mix or shortage) or counts != table[k][1]:
            raise ValueError("Inconsistent warning")
    out = {
        "mix": {k for k, d in rows.items() if d[0]},
        "missing": {k for k, d in rows.items() if d[1]},
        "either": set(rows),
    }
    if tag == "live":
        previous = options()
        if out["mix"] != previous["raw_all"] or out["missing"] != previous["low1"]:
            raise ValueError("Decisions did not reproduce")
    return out


def checked():
    primary = live()
    other = live("alternate")
    choices = {k: primary[k] & other[k] for k in primary}
    return {
        "direct": primary["either"],
        "other": other["either"],
        "agreement": choices["either"],
        "same_reason": choices["mix"] | choices["missing"],
    }


if __name__ == "__main__":
    for row in compare(options()):
        print(*row)
    for row in compare(checked()):
        print(*row)

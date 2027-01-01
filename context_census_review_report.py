"""Recount decisions using the scores alone for selecting the outline."""

from context_census_report import alerts, load, prior, revise, summary
from context_census_review import route


def results():
    cutoff, _, _, _, rows = load("context_census_review.txt")
    _, _, ref = load("moving_remainder_results.txt")
    if {k: d["space"] for k, (_, d) in rows.items()} != {
        k: v[1] for k, v in ref.items()
    }:
        raise ValueError("Different available space")
    if cutoff != load("context_surplus_2.txt")[1][2]["net"]:
        raise ValueError("Different rank calibration")
    methods = {}
    for kind, view, index, keys in alerts():
        if kind != "half" or index != 0:
            continue
        for policy in (
            "skip",
            "both",
            "bright",
            "shorter",
            "matched_forward",
            "matched_reverse",
            "longest_forward",
            "longest_reverse",
        ):
            for name, limit in (("positive", 0), ("validation", cutoff)):
                changes = {}
                for k in sorted(keys):
                    values, masks = rows[k]
                    selected = route(values, limit, policy)
                    if selected and masks[selected][2]:
                        changes[k] = [1, masks[selected]]
                methods[view, name, policy] = changes
    for pair in ("13", "31"):
        for seed in (42, 7):
            for classifier in (42, 7):
                base = prior(pair, seed, classifier)
                for method, changes in methods.items():
                    new = revise(base, changes, 0)
                    yield (
                        pair,
                        seed,
                        classifier,
                        *method,
                        summary(new),
                        [k for k in changes if new[k] != base[k]],
                    )


def proposed():
    cutoff, _, _, _, rows = load("context_census_review.txt")
    selected = {
        view: keys
        for kind, view, index, keys in alerts()
        if kind == "half" and index == 0
    }
    out = {}
    for k in sorted(selected["single"]):
        values, masks = rows[k]
        key = route(values, cutoff, "matched_forward")
        out[k] = [key == "space" and k in selected["stable"], masks[key]]
    return len(rows), out


def final(live=True):
    expected = proposed()
    if live:
        total, rows = load("context_census_live.txt")
        if (total, rows) != expected:
            raise ValueError("Direct review disagrees with recorded proposal counts")
    else:
        total, rows = expected
    for pair in ("13", "31"):
        for seed in (42, 7):
            for classifier in (42, 7):
                base = prior(pair, seed, classifier)
                if total != len(base):
                    raise ValueError("Different test coverage")
                for replace in (False, True):
                    changes = {
                        k: [1, d]
                        for k, (override, d) in rows.items()
                        if d[2]
                        and (
                            not base[k][2]
                            or (replace and override and base[k][2] < d[2] / 2)
                        )
                    }
                    new = revise(base, changes, 0, True)
                    yield (
                        pair,
                        seed,
                        classifier,
                        replace,
                        summary(new),
                        sorted(k for k in changes if base[k][2]),
                    )


if __name__ == "__main__":
    for row in results():
        print(*row)
    for row in final():
        print(*row)

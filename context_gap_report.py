"""Recount missing surface predictions and add them to empty inventory masks."""

from context_light_report import previous
from context_zoom_report import revise
from moving_evidence_audit import load as lines
from moving_modes_report import load, summary


def prior(seed):
    base = previous(seed)
    peak, loc = load("context_reach_results.txt")
    scores = load(
        "context_identity_inner.txt" if seed == 42 else "context_identity_extra2.txt"
    )
    changes = {
        k: [v[0], v[-1]] for k, v in loc.items() if v[2] >= 0 and max(scores[k]) > 0
    }
    return revise(base, changes, peak)


def apply(base, changes, name, replace=False):
    selected = {k: [1, d[name]] for k, d in changes.items() if name in d}
    return revise(base, selected, 0, replace)


def report(data):
    reference = {r[0]: r[3] for r in lines("context_density_results.txt")}
    for product, result in data:
        if result is None:
            continue
        base = {k: [n, 0, 0] for k, n in reference[product].items()}
        for s, (limits, changes) in result[1].items():
            for method in limits:
                yield product, s, method, summary(apply(base, changes, method))
                if product == "screw_bag":
                    for replace in (False, True):
                        yield (
                            "priority" if replace else "fill",
                            s,
                            method,
                            summary(apply(prior(int(s)), changes, method, replace)),
                        )


def border(seed):
    base = prior(seed)
    reference = lines("context_gap_vote_bags.txt")[0][1][1][str(seed)][1]
    measured = load(f"context_gap_border_{seed}.txt")
    eligible = {k for k, d in reference.items() if "mean" in d and not base[k][2]}
    if eligible != measured.keys():
        raise ValueError("Different border coverage")
    yield 0, summary(apply(base, reference, "mean"))
    for radius in ("2", "4", "8"):
        for k, r in measured.items():
            _n, h, p = reference[k]["mean"]
            if r[radius][1] < h or r[radius][2] < p:
                raise ValueError("Expansion dropped a pixel")
        yield int(radius), summary(apply(base, measured, radius))


if __name__ == "__main__":
    for group in (("bags", "others"), ("vote_bags", "vote_box", "vote_juice")):
        data = [r for name in group for r in lines("context_gap_" + name + ".txt")]
        if len(data) != 5 or {r[0] for r in data} != {
            r[0] for r in lines("context_density_results.txt")
        }:
            raise ValueError("Missing or repeated product")
        for record in report(data):
            print(*record)
    for seed in (42, 7):
        for radius, stats in border(seed):
            print("border", seed, radius, stats)

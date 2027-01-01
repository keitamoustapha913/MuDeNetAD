"""Recount alternatives after the previous confirmed neural scale review."""

from context_zoom_report import revise
from moving_modes_report import load, summary


def previous(seed):
    rows = load("context_errors_results.txt")[str(seed)]
    _, limit, changes = load(f"context_zoom_fit_{seed}.txt")
    confirmed = load(f"context_zoom_verify_{seed}.txt")
    return revise(
        rows, {k: changes[k] for k, (_, h, _) in confirmed.items() if h}, limit, True
    )


def compare(seed):
    base = previous(seed)
    yield "previous", summary(base)
    peak, locations = load("context_reach_results.txt")
    edge_limit, edge = load("context_edge_results.txt")
    if edge_limit != peak or {k: [v[0], v[-1]] for k, v in locations.items()} != edge:
        raise ValueError("Boundary replay differs")
    for mode, index in (("distance", 1), ("reach", 2)):
        candidates = {
            k: edge[k]
            for k, v in locations.items()
            if (v[index] > 1 if index == 1 else v[index] >= 0)
        }
        yield mode, summary(revise(base, candidates, peak))
    for label in ("results", "inner"):
        scores = load(f"context_identity_{label}.txt")
        if scores.keys() != edge.keys():
            raise ValueError("Different identity candidates")
        i = (42, 7).index(seed)
        high = {k: r for k, r in edge.items() if scores[k][i] > 0}
        yield label, summary(revise(base, high, peak))
        inside = {k: r for k, r in high.items() if locations[k][2] >= 0}
        yield label + "_inside", summary(revise(base, inside, peak))
    for label in ("inner", "extra2", "results", "extra3"):
        scores = load(f"context_identity_{label}.txt")
        if scores.keys() != edge.keys():
            raise ValueError("Different candidates")
        accepted = {
            k: r for k, r in edge.items() if max(scores[k]) > 0 and locations[k][2] >= 0
        }
        yield "either_" + label, summary(revise(base, accepted, peak))
    _, limit, changes, evidence = load(f"context_light_{seed}.txt")
    if evidence.keys() != changes.keys():
        raise ValueError("Different photo coverage")
    for i, method in enumerate(("zoom_match", "core", "edge")):
        cutoff, matched = load(f"context_{method}_results.txt")
        yield method, summary(revise(base, matched, cutoff, True))
        if i >= 2:
            continue
        selected = {}
        for key, options in evidence.items():
            value, (area, hit, pred) = options[i]
            if (
                (value > cutoff) != (key in matched)
                or not 0 <= hit <= min(area, pred)
                or pred != changes[key][1][2]
            ):
                raise ValueError(key)
            if value > cutoff and hit:
                if matched[key][1][2] != area:
                    raise ValueError(key)
                selected[key] = changes[key]
        yield "confirmed_" + method, summary(revise(base, selected, limit, True))
    yield "new_first", summary(revise(base, changes, limit, True))
    yield "new_fill", summary(revise(base, changes, limit))


if __name__ == "__main__":
    for s in (42, 7):
        for name, stats in compare(s):
            print(s, name, stats)

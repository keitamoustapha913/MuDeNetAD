"""Measure standalone detections and replay additions to empty predictions."""

from context_tint_report import baseline, lines, load, revise, summary


def prior(pair, seed, classifier):
    changes = load("context_tint_confirm.txt")[-1]["scales"]
    return revise(
        baseline(pair, seed, classifier), {k: [1, d] for k, d in changes.items()}, 0
    )


def results(rendered=False):
    truth = {p: ref for p, _, _, ref, _ in lines("context_density_results.txt")}
    for i in range(5):
        tag = "live_" if rendered else ""
        product, record = load(f"context_streak_{tag}{i}.txt")
        ref = truth.pop(product)
        if record is None:
            yield product, "abstain"
            continue
        limits, rows = record
        if limits.keys() != rows.keys():
            raise ValueError("Missing method")
        empty = {k: [n, 0, 0] for k, n in ref.items()}
        for name, counts in rows.items():
            changes = {k: [1, d] for k, d in counts.items()}
            yield product, name, summary(revise(empty, changes, 0))
        if product == "screw_bag":
            yield from replay(rows, ref)
    if truth:
        raise ValueError("Incomplete collections")


def replay(rows, ref):
    for pair in ("13", "31"):
        for seed in (42, 7):
            for classifier in (42, 7):
                base = prior(pair, seed, classifier)
                if {k: d[0] for k, d in base.items()} != ref:
                    raise ValueError("Annotation mismatch")
                for name, counts in rows.items():
                    changes = {k: [1, d] for k, d in counts.items()}
                    new = revise(base, changes, 0)
                    yield (
                        pair,
                        seed,
                        classifier,
                        name,
                        summary(new),
                        [k for k in changes if not base[k][2] and new[k][1]],
                    )


def spatial():
    product, (limits, rows) = load("context_streak_spatial_bags.txt")
    ref = {p: r for p, _, _, r, _ in lines("context_density_results.txt")}
    if product != "screw_bag" or limits.keys() != rows.keys():
        raise ValueError("Invalid spatial run")
    yield from replay(rows, ref[product])


def verified():
    truth = {p: ref for p, _, _, ref, _ in lines("context_density_results.txt")}
    for i in range(5):
        product, a = load(f"context_streak_{i}.txt")
        name, b = load(f"context_streak_live_{i}.txt")
        if product != name:
            raise ValueError("Different products")
        ref = truth.pop(product)
        accepted = {k: d for k, d in b[1]["average1"].items() if k in a[1]["distance0"]}
        empty = {k: [n, 0, 0] for k, n in ref.items()}
        changes = {k: [1, d] for k, d in accepted.items()}
        yield product, "verified", summary(revise(empty, changes, 0))
        if product == "screw_bag":
            yield from replay({"verified": accepted}, ref)
    if truth:
        raise ValueError("Missing product")


if __name__ == "__main__":
    for rendered in (False, True):
        for row in results(rendered):
            print(*row)
    for row in spatial():
        print("spatial", *row)
    for row in verified():
        print(*row)

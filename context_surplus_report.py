"""Audit proposals in isolation and after the healthy-profile check."""

from context_streak_report import lines, load, prior, revise, summary


def baseline(pair, seed, classifier):
    a = load("context_streak_2.txt")[-1][1]["distance0"]
    b = load("context_streak_live_2.txt")[-1][1]["average1"]
    return revise(
        prior(pair, seed, classifier), {k: [1, d] for k, d in b.items() if k in a}, 0
    )


def verify(rows, limits):
    if set(rows) != {name + s for name in limits for s in ("", "_bright")}:
        raise ValueError("Unexpected methods")
    for name in limits:
        for key, (n, h, p) in rows[name + "_bright"].items():
            total, hits, size = rows[name][key]
            if n != total or not (0 <= h <= hits <= n and 0 <= p - h <= size - hits):
                raise ValueError("Non-nested masks")


def compare(ref, rows):
    for pair in ("13", "31"):
        for seed in (42, 7):
            for classifier in (42, 7):
                base = baseline(pair, seed, classifier)
                if {k: d[0] for k, d in base.items()} != ref:
                    raise ValueError("Different annotations")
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


def results():
    truth = {p: ref for p, _, _, ref, _ in lines("context_density_results.txt")}
    for i in range(5):
        product, record = load(f"context_surplus_{i}.txt")
        ref = truth.pop(product)
        if record is None:
            yield product, "abstain"
            continue
        count, sizes, limits, rows = record
        verify(rows, limits)
        yield product, count, sizes, limits
        empty = {k: [n, 0, 0] for k, n in ref.items()}
        for name, counts in rows.items():
            yield (
                product,
                name,
                summary(revise(empty, {k: [1, d] for k, d in counts.items()}, 0)),
            )
        if product == "screw_bag":
            yield from compare(ref, rows)
    if truth:
        raise ValueError("Missing product")


def roles():
    consistent, centers, spread, limit, data = load("context_surplus_roles.txt")
    if len(centers) != 2 or min(spread) < 1 or consistent <= 0 or limit <= 0:
        raise ValueError("Invalid roles")
    product, (_, _, _, original) = load("context_surplus_2.txt")
    ref = {p: r for p, _, _, r, _ in lines("context_density_results.txt")}[product]
    if {k: v["reference"] for k, v in data.items()} != original["net"]:
        raise ValueError("Proposal training changed")
    methods = {
        source + "_" + mode
        for source in ("length", "shape", "neural", "support", "joint")
        for mode in ("odd", "repeat", "mixed")
    }
    rows = {name + s: {} for name in sorted(methods) for s in ("", "_bright")}
    for k, variants in data.items():
        if not methods <= variants.keys():
            raise ValueError("Missing assignment")
        for name, d in variants.items():
            if name != "reference":
                rows[name][k] = d
    verify(rows, methods)
    yield from compare(ref, rows)


if __name__ == "__main__":
    for row in results():
        print(*row)
    for row in roles():
        print(*row)

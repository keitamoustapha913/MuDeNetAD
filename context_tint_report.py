"""Recount color proposals and measure the incremental impact on inventory."""

from context_gap_report import lines, load, prior, revise, summary


def baseline(pair, seed, classifier):
    _, _, held, rows = load("context_fringe.txt")[pair]
    limit = max(r[1][2] - r[0][2] for r in held)
    fixed = load("context_quorum.txt")[pair]
    changes = {}
    for k, both in rows.items():
        if k.startswith("audit/"):
            continue
        grown = fixed["grow3"][k]
        fallback = grown[2] - fixed["core3"][k][2] > limit
        changes[k] = [1, grown if fallback else both[(42, 7).index(classifier)]]
    return revise(prior(seed), changes, 0)


def proposals(rows, truth):
    schemes = {
        name: {} for name in ("fine", "coarse", "joint", "intersection", "union")
    }
    for k, (a, b, shared) in rows.items():
        n = truth[k]
        union = [n, a[1] + b[1] - shared[1], a[2] + b[2] - shared[2]]
        for m, h, p in (a, b, shared, union):
            if m != n or not 0 <= h <= min(m, p):
                raise ValueError("Invalid overlap")
        for _, h, p in (a, b):
            if h < shared[1] or p - h < shared[2] - shared[1]:
                raise ValueError("Invalid shared pixels")
        for name, d in zip(
            schemes, (a, b, a if shared[2] else None, shared, union), strict=True
        ):
            if d and d[2]:
                schemes[name][k] = [1, d]
    return schemes


def confirmed(product, bounds, alt):
    name, limits, expanded, options = load("context_tint_confirm.txt")
    if (
        name != product
        or bounds != limits
        or any(peak > limit for (peak, _), limit in zip(limits, expanded, strict=True))
    ):
        raise ValueError("Calibration changed")
    if options["either"] != options["expanded"] | options["scales"]:
        raise ValueError("Inconsistent combined gate")
    for key, (n, h, p) in options["agree"].items():
        if not 0 <= h <= min(n, p) or p == 0:
            raise ValueError("Empty agreement")
        for total, hits, size in alt[key][:2]:
            if total != n or hits < h or size - hits < p - h:
                raise ValueError("Unconfirmed pixels")
    for mode, rows in options.items():
        if any(options["agree"].get(k) != d for k, d in rows.items()):
            raise ValueError("Unexpected change to mask")
        yield mode, {k: [1, d] for k, d in rows.items()}


def results():
    truth = {p: v for p, _, _, v, _ in lines("context_density_results.txt")}
    for i in range(5):
        product, limits, rows = load(f"context_tint_{i}.txt")
        ref = truth.pop(product)
        if len(limits) != 2 or not all(peak >= level >= 0 for peak, level in limits):
            raise ValueError("Invalid calibration")
        methods = proposals(rows, ref)
        empty = {k: [n, 0, 0] for k, n in ref.items()}
        other, bounds, alt = load(f"context_tint_pair_{i}.txt")
        if (
            product != other
            or len(bounds) != 4
            or not all(peak >= level >= 0 for peak, level in bounds)
        ):
            raise ValueError("Invalid pair calibration")
        labels = ("paired3", "second3", "paired7", "second7")
        for label in labels:
            methods[label] = {}
        for key, counts in alt.items():
            for label, d in zip(labels, counts, strict=True):
                if d[0] != ref[key] or not 0 <= d[1] <= min(d[0], d[2]):
                    raise ValueError("Invalid paired overlap")
                if d[2]:
                    methods[label][key] = [1, d]
        if product == "screw_bag":
            methods.update(confirmed(product, bounds, alt))
        if product == "pushpins":
            for initial in (42, 7, 13, 29):
                p0, s0, _, archive = load(f"context_chip_live_{initial}.txt")
                base = {k: v[1][0] for k, v in archive.items()}
                if (
                    p0 != product
                    or s0 != initial
                    or {k: d[0] for k, d in base.items()} != ref
                ):
                    raise ValueError("Different pin archive")
                for name, changes in methods.items():
                    yield "pins", initial, name, summary(revise(base, changes, 0))
        for name, changes in methods.items():
            yield product, name, summary(revise(empty, changes, 0))
        if product == "screw_bag":
            for pair in ("13", "31"):
                for seed in (42, 7):
                    for classifier in (42, 7):
                        base = baseline(pair, seed, classifier)
                        if {k: d[0] for k, d in base.items()} != ref:
                            raise ValueError("Different annotations")
                        for name, changes in methods.items():
                            new = revise(base, changes, 0)
                            yield (
                                pair,
                                seed,
                                classifier,
                                name,
                                summary(new),
                                [k for k in changes if not base[k][2] and new[k][1]],
                            )
    if truth:
        raise ValueError("Missing product")


if __name__ == "__main__":
    for row in results():
        print(*row)

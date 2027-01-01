"""Recount replacement masks after the periodic texture review."""

from context_ripple_report import load, prior, revise, summary


def baseline(pair, seed, classifier):
    b = prior(pair, seed, classifier)
    return revise(
        b,
        {k: [1, d] for k, d in load("context_ripple.txt")[-1]["2_5_trace"].items()},
        0,
    )


def compare(b, width):
    total, _, _, rows = load(f"context_weave_{width}.txt")
    if len(b) != total:
        raise ValueError("Incomplete coverage")
    for gate in ("any", "all", "mean", "max"):
        for method in next(iter(rows.values()))[1]:
            new = b.copy()
            for k, (r, masks) in rows.items():
                flags = {
                    "any": max(r),
                    "all": min(r),
                    "mean": min(r[:3]),
                    "max": min(r[3:]),
                }
                if flags[gate] > 1:
                    n, h, p = masks[method]
                    if n != b[k][0] or not 0 <= h <= min(n, p):
                        raise ValueError("Invalid counts")
                    if p:
                        new[k] = masks[method]
            yield gate, method, summary(new), [k for k in new if b[k] != new[k]]


def replacement(b, tag, style):
    total, rows = load(f"context_weave_{tag}.txt")
    if len(b) != total:
        raise ValueError("Incomplete coverage")
    if tag == "live":
        expected = {
            k for k, (r, _) in load("context_weave_17.txt")[-1].items() if min(r) > 1
        }
        if expected != rows.keys():
            raise ValueError("Coarse gate did not reproduce")
    new = b.copy()
    for k, masks in rows.items():
        n, h, p = masks[style]
        if n != b[k][0] or not 0 <= h <= min(n, p):
            raise ValueError("Invalid annotation counts")
        if p:
            new[k] = masks[style]
    return new


def confirmed(b, tag, witness):
    total, rows = load(f"context_weave_{witness}.txt")
    if len(b) != total:
        raise ValueError("Incomplete witness")
    new = replacement(b, tag, "full")
    return {k: new[k] if k in rows else old for k, old in b.items()}


def live():
    for pair in ("13", "31"):
        for seed in (42, 7):
            for classifier in (42, 7):
                b = baseline(pair, seed, classifier)
                for tag, witness in (
                    ("live", "alternate"),
                    ("alternate", "live"),
                    ("repeat", "other"),
                    ("other", "repeat"),
                ):
                    final = confirmed(b, tag, witness)
                    yield (
                        pair,
                        seed,
                        classifier,
                        tag,
                        "confirmed",
                        summary(b),
                        summary(final),
                        sum(final[k] != b[k] for k in b),
                    )
                    for style in ("full", "third", "otsu"):
                        new = replacement(b, tag, style)
                        yield (
                            pair,
                            seed,
                            classifier,
                            tag,
                            style,
                            summary(b),
                            summary(new),
                            sum(new[k] != b[k] for k in b),
                        )


if __name__ == "__main__":
    b = baseline("31", 7, 7)
    for width in (17, 9):
        for gate, method, metrics, changed in compare(b, width):
            print(width, gate, method, metrics, len(changed))

    for row in live():
        print(*row)

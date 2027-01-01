"""Measure changes after the visible-pair review on the same bag photos."""

from context_mixture_report import baseline, load, revise, summary


def prior(pair, seed, classifier):
    b = baseline(pair, seed, classifier)
    total, additions = load("context_mixture_live.txt")
    count, *_, rows = load("context_truncation.txt")
    if len(b) != total or count != total:
        raise ValueError("Incomplete coverage")
    a = revise(b, {k: [1, d] for k, (_, _, d) in additions.items()}, 0)
    return revise(a, {k: [1, d[-1]] for k, (_, d) in rows.items()}, 0)


def results():
    total, _, methods = load("context_ripple.txt")
    for pair in ("13", "31"):
        for seed in (42, 7):
            for classifier in (42, 7):
                b = prior(pair, seed, classifier)
                if total != len(b):
                    raise ValueError("Different test coverage")
                for name, rows in methods.items():
                    if any(
                        b[k][0] != n or not 0 <= h <= min(n, p)
                        for k, (n, h, p) in rows.items()
                    ):
                        raise ValueError("Invalid annotation counts")
                    new = revise(b, {k: [1, d] for k, d in rows.items()}, 0)
                    yield (
                        pair,
                        seed,
                        classifier,
                        name,
                        summary(b),
                        summary(new),
                        sorted(k for k in rows if b[k] != new[k]),
                    )


if __name__ == "__main__":
    for row in results():
        print(*row)

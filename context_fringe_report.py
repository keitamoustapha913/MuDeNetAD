"""Verify fixed and adaptive boundary edits on the same proposed gaps."""

from context_split_report import load, prior, revise, summary


def validate(counts):
    core, outer, first, second = counts
    for middle in (first, second):
        for (n, h, p), (total, hits, size) in ((core, middle), (middle, outer)):
            if not (
                n == total
                and 0 <= h <= hits <= n
                and 0 <= p - h <= size - hits
                and p > 0
            ):
                raise ValueError("Edit outside disputed pixels")


def dice(counts):
    n, h, p = counts
    return 200 * h / (n + p)


def results():
    saved = load("context_fringe.txt")
    reference = load("context_quorum.txt")
    if set(saved) != {"13", "31"}:
        raise ValueError("Missing assignment")
    bases = {seed: prior(seed) for seed in (42, 7)}
    for pair, (size, pixels, held, rows) in saved.items():
        fixed = reference[pair]
        if rows.keys() != fixed["core3"].keys() or not held or size <= 0 or pixels <= 0:
            raise ValueError("Incomplete proposals")
        for counts in held:
            validate(counts)
        yield (
            pair,
            "practice",
            size,
            pixels,
            len(held),
            [
                round(sum(map(dice, group)) / len(held), 3)
                for group in zip(*held, strict=True)
            ],
        )
        for key, both in rows.items():
            validate([fixed["core3"][key], fixed["grow3"][key], *both])
        for seed, base in bases.items():

            def apply(masks, base=base):
                return revise(
                    base,
                    {k: [1, d] for k, d in masks.items() if not k.startswith("audit/")},
                    0,
                )

            grown = apply(fixed["grow3"])
            for index, model in enumerate((42, 7)):
                changes = {k: v[index] for k, v in rows.items()}
                new = apply(changes)
                diff = {
                    k: dice(new[k]) - dice(grown[k])
                    for k in new
                    if k.startswith("structural_anomalies/") and new[k] != grown[k]
                }
                yield (
                    pair,
                    seed,
                    model,
                    summary(new),
                    sum(v > 0 for v in diff.values()),
                    sum(v < 0 for v in diff.values()),
                    round(summary(new)[5] - summary(grown)[5], 3),
                    {k.split("/")[-1]: round(v, 2) for k, v in diff.items()},
                )


def guarded():
    reference = load("context_quorum.txt")
    bases = {seed: prior(seed) for seed in (42, 7)}
    for pair, (_, _, held, rows) in load("context_fringe.txt").items():
        fixed = reference[pair]
        core, grown = fixed["core3"], fixed["grow3"]
        sizes = sorted(v[1][2] - v[0][2] for v in held)
        for limit in sizes[-2:]:
            fallback = {k for k in rows if grown[k][2] - core[k][2] > limit}
            for seed, base in bases.items():
                previous = summary(
                    revise(
                        base,
                        {
                            k: [1, d]
                            for k, d in grown.items()
                            if not k.startswith("audit/")
                        },
                        0,
                    )
                )
                for j, model in enumerate((42, 7)):
                    changes = {
                        k: [1, grown[k] if k in fallback else v[j]]
                        for k, v in rows.items()
                        if not k.startswith("audit/")
                    }
                    new = summary(revise(base, changes, 0))
                    yield (
                        pair,
                        limit,
                        sorted(k.split("/")[-1] for k in fallback),
                        seed,
                        model,
                        new,
                        round(new[5] - previous[5], 3),
                        round(new[6] - previous[6], 3),
                    )


if __name__ == "__main__":
    for row in results():
        print(*row)
    for row in guarded():
        print(*row)

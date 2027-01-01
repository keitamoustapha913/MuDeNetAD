"""Audit selection across separate training, practice and clean audit sets."""

from context_gap_report import lines, load, prior, revise, summary
from context_split import partitions
from context_trial import penalized


def check_indices(flags, size):
    for ids in flags.values():
        if len(set(ids)) != len(ids) or any(
            type(index) is not int or not 0 <= index < size for index in ids
        ):
            raise ValueError("Invalid control index")


def validate(record, n):
    _, sizes, checks, choices, outputs = record
    if sizes != list(map(len, partitions(range(n)))) or len(outputs) != 2:
        raise ValueError("Different splits")
    if set(checks) != {"1", "3"} or checks.keys() != choices.keys():
        raise ValueError("Missing practice split")
    keys = set()
    for i, tests in checks.items():
        if len(tests) != 2:
            raise ValueError("Missing training seed")
        for (stats, alerts, count), (limits, _, _) in zip(tests, outputs, strict=True):
            if count != sizes[int(i)] or alerts.keys() != limits.keys():
                raise ValueError("Mismatched practice coverage")
            check_indices(alerts, count)
            for m, h, d in stats.values():
                if not 0 < m <= count or not 0 <= h <= m or not 0 <= d <= h / m + 1e-10:
                    raise ValueError("Invalid synthetic counts")
        route = penalized(tests)
        if (list(route) if route else None) != choices[i]:
            raise ValueError("Different selection")
        if route:
            keys.add(f"{route[1]}_{route[2]}")
    for limits, flags, results in outputs:
        if flags.keys() != limits.keys() or results.keys() != keys:
            raise ValueError("Different methods")
        check_indices(flags, sum(sizes[4:]))


def data():
    ref = {
        p: (n, counts) for p, n, _, counts, _ in lines("context_density_results.txt")
    }
    for fit, tag in [(0, "ref_"), (2, "")]:
        rows = [row for i in range(3) for row in lines(f"context_split_{tag}{i}.txt")]
        if len(rows) != len(ref) or {p for p, _ in rows} != ref.keys():
            raise ValueError("Missing product")
        for p, row in rows:
            n, truth = ref[p]
            if row is not None:
                validate(row, n)
            yield fit, p, truth, row


def results():
    reference = load("context_trial_live.txt")
    for fit, p, truth, row in data():
        if row is None:
            yield fit, p, "no contrast"
            continue
        _, sizes, _checks, choices, outputs = row
        for split, choice in choices.items():
            if not choice:
                yield fit, p, split, "abstain"
                continue
            value, method, radius = choice
            for j, (seed, (_, alarms, proposals)) in enumerate(
                zip((42, 7), outputs, strict=True)
            ):
                rows = proposals[f"{method}_{radius}"]
                if (
                    fit == 0
                    and split == "1"
                    and p == "screw_bag"
                    and (choice != reference[0] or rows != reference[1][j])
                ):
                    raise ValueError("Original run did not reproduce")
                base = (
                    prior(seed)
                    if p == "screw_bag"
                    else {k: [v, 0, 0] for k, v in truth.items()}
                )
                if base.keys() != truth.keys() or any(
                    v[0] != truth[k] for k, v in base.items()
                ):
                    raise ValueError("Different annotations")
                new = revise(base, {k: [1, d] for k, d in rows.items()}, 0)
                yield (
                    fit,
                    p,
                    split,
                    seed,
                    round(value, 4),
                    method,
                    radius,
                    len(alarms[method]),
                    sum(sizes[4:]),
                    summary(new),
                )


if __name__ == "__main__":
    for record in results():
        print(*record)

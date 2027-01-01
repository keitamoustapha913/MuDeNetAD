"""Verify synthetic selection, candidate coverage and test counts from the surface trials."""

from context_gap_report import lines, prior, revise, summary
from context_trial import penalized, select, stable_choice


def records():
    data = [r for i in range(3) for r in lines(f"context_trial_{i}.txt")]
    original = dict(
        r
        for tag in ("bags", "juice", "box")
        for r in lines("context_gap_vote_" + tag + ".txt")
    )
    reference = {r[0]: r[3] for r in lines("context_density_results.txt")}
    if len(data) != len(reference) or {r[0] for r in data} != reference.keys():
        raise ValueError("Different photo collections")
    for product, result in data:
        if result is None:
            if original[product] is not None:
                raise ValueError("Different activation")
            yield product, None, None, None
            continue
        if set(result) != {"42", "7"}:
            raise ValueError("Missing seed")
        for s, (limits, stats, choice, rows) in result.items():
            previous, proposals = original[product][1][s]
            found = select(stats)
            if previous != limits or (list(found) if found else None) != choice:
                raise ValueError("Calibration or selection mismatch")
            if choice:
                _, method, radius = choice
                if rows.keys() != {k for k, d in proposals.items() if method in d}:
                    raise ValueError("Missing proposals")
                for k, (n, h, p) in rows.items():
                    orig = proposals[k][method]
                    if (
                        orig[0] != n
                        or h < orig[1]
                        or p < orig[2]
                        or (not radius and rows[k] != orig)
                    ):
                        raise ValueError("Expansion mismatch")
            elif rows:
                raise ValueError("Unexpected proposal")
            base = {k: [n, 0, 0] for k, n in reference[product].items()}
            if product == "screw_bag":
                base = prior(int(s))
            changes = {k: [1, d] for k, d in rows.items()}
            yield product, s, choice, summary(revise(base, changes, 0))


def choices():
    data = dict(r for i in range(3) for r in lines(f"context_trial_{i}.txt"))
    controls = dict(r for i in range(3) for r in lines(f"context_intact_{i}.txt"))
    counts = {
        p: len(range(1, n, 6)) for p, n, *_ in lines("context_density_results.txt")
    }
    if data.keys() != controls.keys() or data.keys() != counts.keys():
        raise ValueError("Incomplete collections")
    for p, result in data.items():
        control = controls[p]
        if result is None:
            if control is not None:
                raise ValueError("Unexpected control")
            yield p, None, None
            continue
        tests = []
        for seed, (limits, stats, *_) in result.items():
            ref, flags = control[seed]
            if ref != limits or flags.keys() != limits.keys():
                raise ValueError("Changed intact calibration")
            tests.append((stats, flags, counts[p]))
        yield p, stable_choice([(d, f) for d, f, _ in tests]), penalized(tests)


def verified():
    from moving_modes_report import load

    active = {p: c for p, _, c in choices() if c}
    choice, results = load("context_trial_live.txt")
    if active != {"screw_bag": tuple(choice)} or len(results) != 2:
        raise ValueError("Different live route")
    for seed, rows in zip((42, 7), results, strict=True):
        base = prior(seed)
        updated = revise(base, {k: [1, d] for k, d in rows.items()}, 0)
        expected = load(f"context_gap_border_{seed}.txt")
        if {k: v for k, v in updated.items() if v != base[k]} != {
            k: d[str(choice[2])] for k, d in expected.items()
        }:
            raise ValueError("Different projected pixels")
        yield seed, summary(updated)


if __name__ == "__main__":
    for record in records():
        print(*record)
    for record in choices():
        print("routes", *record)
    for record in verified():
        print("verified", *record)

"""Recount connected region predictions across all five collections."""

from pathlib import Path

from context_density_audit import summarize_runs
from moving_evidence_audit import baseline, load


def records(data, reference):
    if len(data) != len(reference) or {p for p, _ in data} != reference.keys():
        raise ValueError("Incomplete coverage")
    result = {name: {} for name in ("42_0", "42_1", "7_0", "7_1")}
    for product, runs in data:
        if set(runs) != {"42", "7"}:
            raise ValueError("Unexpected runs")
        truth = reference[product]
        for seed, variants in runs.items():
            if len(variants) != 2:
                raise ValueError("Missing method")
            for i, (limit, rows) in enumerate(variants):
                if (
                    limit < 0
                    or not rows.keys() <= truth.keys()
                    or any(
                        n != truth[p] or not 0 <= h <= min(n, a)
                        for p, (n, h, a) in rows.items()
                    )
                ):
                    raise ValueError("Invalid prediction")
                result[f"{seed}_{i}"][product] = {
                    p: rows.get(p, [n, 0, 0]) for p, n in truth.items()
                }
    return result


def audit(data):
    reference = baseline(Path("paired_fresh_42.txt").read_text().splitlines())
    yield from summarize_runs(records(data, reference))


if __name__ == "__main__":
    for row in audit(load("context_region_results.txt")):
        print(*row)

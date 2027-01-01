"""Compare channel standardization against both previously verified scoring rules."""

from pathlib import Path

from context_density_audit import summarize
from moving_evidence_audit import baseline, load
from normal_parts.live_evaluate import report


def audit(result):
    product, stats, truth, runs = result
    reference = baseline(Path("paired_fresh_42.txt").read_text().splitlines())
    if truth != reference[product] or set(runs) != {"42", "7"} or len(stats) != 3:
        raise ValueError("Incomplete coverage")
    [peaks] = [
        row[-1] for row in load("context_density_results.txt") if row[0] == product
    ]
    [regions] = [
        row[-1] for row in load("context_region_results.txt") if row[0] == product
    ]
    for seed, (peak, region) in runs.items():
        for label, rows in [
            ("peak", peaks[seed + "_0"][2]),
            ("adjusted_peak", peak),
            ("region", regions[seed][0][1]),
            ("adjusted_region", region),
        ]:
            if not rows.keys() <= truth.keys() or any(
                v[0] != truth[k] for k, v in rows.items()
            ):
                raise ValueError("Unexpected annotation")
            counts = {key: rows.get(key, [n, 0, 0]) for key, n in truth.items()}
            yield seed, label, *summarize(report({product: counts})["all"])


if __name__ == "__main__":
    [result] = load("context_exposure_results.txt")
    for record in audit(result):
        print(*record)

"""Audit pose and occupancy separately using the same annotations."""

from pathlib import Path

from context_density_audit import summarize
from moving_evidence_audit import baseline, load
from normal_parts.live_evaluate import report


def audit(data, isolated):
    product, axes, _, counts, truth, empty, results = data
    reference = baseline(Path("paired_fresh_42.txt").read_text().splitlines())
    if truth != reference[product] or data[:-1] != isolated[:-1]:
        raise ValueError("Different cells or annotation counts")
    [(train, valid)] = [
        (n, v) for p, n, v, *_ in load("context_density_results.txt") if product == p
    ]
    k = (len(axes[0]) - 1) * (len(axes[1]) - 1)
    if counts[:2] != [train * k, valid * k] or counts[2] > len(truth) * k:
        raise ValueError("Inconsistent occupancy")

    def metrics(rows):
        if not rows.keys() <= truth.keys() or any(
            v[0] != truth[p] for p, v in rows.items()
        ):
            raise ValueError("Unexpected photo or annotation")
        records = {key: rows.get(key, [n, 0, 0]) for key, n in truth.items()}
        scores = report({product: records})["all"]
        return [*summarize(scores), round(scores["logical_anomalies"]["mean"], 3)]

    yield "vacancy", "only", "empty", *metrics(empty)
    for label, models, poses in [
        ("base", results, [0, 1]),
        ("isolated", isolated[-1], [1]),
    ]:
        if set(models) != {f"{i}_{seed}" for i in poses for seed in (None, 42, 7)}:
            raise ValueError("Missing or repeated variant")
        for key, (_, methods) in models.items():
            for method, rows in zip(("peak", "region"), methods, strict=True):
                yield label, key, method, *metrics(rows)
                yield label, key, method + "_occupied", *metrics(rows | empty)


if __name__ == "__main__":
    for row in audit(
        load("context_cells_results.txt")[0], load("context_cells_isolated.txt")[0]
    ):
        print(*row)

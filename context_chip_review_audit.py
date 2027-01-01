"""Reconcile per-image proposals with the batch comparison and count recoveries."""

from context_absence_audit import summary
from context_chip_audit import merge
from context_complete_cells_audit import audit as validate
from moving_evidence_audit import load


def audit():
    list(validate())
    for seed in (42, 7, 13, 29):
        [product, s, _, prior] = load(f"context_complete_cells_{seed}.txt")[0]
        name, primary, limits, rows = load(f"context_chip_review_{seed}.txt")[0]
        [original] = load(f"context_chip_{seed}.txt")
        threshold, variants = original[2]["recenter"]
        if (
            (name, primary) != (product, s)
            or seed != s
            or threshold != limits[0]
            or limits[1] < threshold
            or rows[0] != variants[0]
        ):
            raise ValueError(f"Unexpected fit {seed}")
        for label, alerts in zip(
            ("validation", "maximum", "distance"), rows, strict=True
        ):
            if not alerts.keys() <= rows[0].keys():
                raise ValueError("Additional alerts")
            scores = merge(prior, alerts, "direction")
            recovered = [
                k for k, (_, h, _) in scores.items() if h and not prior[k][1][1]
            ]
            lost = [k for k, (_, h, _) in scores.items() if not h and prior[k][1][1]]
            yield (
                seed,
                label,
                *summary({name: scores}),
                [k.split("/")[-1] for k in recovered],
                [k.split("/")[-1] for k in lost],
            )


if __name__ == "__main__":
    for row in audit():
        print(*row)

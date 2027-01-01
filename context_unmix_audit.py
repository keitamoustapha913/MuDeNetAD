"""Replace only verified excess-cell predictions and retain vacancy precedence."""

from context_completion_audit import prior_records
from context_density_audit import summarize, supplement
from context_tail_audit import audit as validate
from moving_evidence_audit import load
from normal_parts.live_evaluate import report


def audit(data):
    product, stretch, runs = data
    [tail] = load("context_tail_results.txt")
    list(validate(tail))
    [completion] = load("context_completion_results.txt")
    [pairs] = load("context_pairs_results.txt")
    [cells] = load("context_cells_results.txt")
    name, records = prior_records()
    if name != product or set(runs) != {"42", "7"}:
        raise ValueError("Unexpected coverage")
    for seed, variants in runs.items():
        changes = tail[-1][seed + "_remove"][1][2] | completion[-1][seed][2]
        before = supplement(
            records[seed], {k: changes.get(k, [n, 0, 0]) for k, n in tail[1].items()}
        )
        original = pairs[-1][seed][2][1]
        if variants[0] != original:
            raise ValueError("Original pair comparison mismatch")
        for label, alerts in zip(
            ("before", "0.5", "0.75", "0.9"), variants, strict=True
        ):
            if alerts.keys() != original.keys() or any(
                v[0] != before[k][0]
                or not 0 <= v[1] <= min(v[0], v[2])
                or v[2] > original[k][2]
                for k, v in alerts.items()
            ):
                raise ValueError("Unexpected change")
            rows = before | {k: v for k, v in alerts.items() if k not in cells[-2]}
            yield stretch, seed, label, *summarize(report({product: rows})["all"])


if __name__ == "__main__":
    for mode in ("plain", "results", "binary", "oval"):
        for row in audit(load(f"context_unmix_{mode}.txt")[0]):
            print(*row)

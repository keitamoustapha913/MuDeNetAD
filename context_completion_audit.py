"""Measure fragment predictions as a fallback for previously empty masks."""

from context_density_audit import summarize, supplement
from context_pairs_audit import audit as pair_audit
from moving_evidence_audit import load
from normal_parts.live_evaluate import report


def prior_records():
    [cells] = load("context_cells_results.txt")
    [pairs] = load("context_pairs_results.txt")
    list(pair_audit(pairs, cells, load("context_cells_isolated.txt")[0]))
    result = {}
    for seed in ("42", "7"):
        changes = cells[-1]["0_" + seed][1][1] | pairs[-1][seed][2][1] | cells[-2]
        result[seed] = {key: changes.get(key, [n, 0, 0]) for key, n in cells[4].items()}
    return cells[0], result


def audit(data):
    product, _, _, truth, runs = data
    name, records = prior_records()
    if name != product or set(runs) != {"None", "42", "7"}:
        raise ValueError("Unexpected product or method")
    for seed, prior in records.items():
        yield seed, "original", "base", *summarize(report({product: prior})["all"])
        for encoder in ("None", seed):
            for mode, alerts in zip(
                ("contrast", "bounds", "brightness"), runs[encoder], strict=True
            ):
                if not alerts.keys() <= truth.keys() or any(
                    v[0] != truth[k] for k, v in alerts.items()
                ):
                    raise ValueError("Unexpected photo or annotation")
                rows = supplement(
                    prior, {key: alerts.get(key, [n, 0, 0]) for key, n in truth.items()}
                )
                yield seed, encoder, mode, *summarize(report({product: rows})["all"])


if __name__ == "__main__":
    for row in audit(load("context_completion_results.txt")[0]):
        print(*row)

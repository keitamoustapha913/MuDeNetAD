"""Measure excess localization with matched vacancy and appearance policies."""

from context_cells_audit import audit as cell_audit
from context_density_audit import summarize
from moving_evidence_audit import load
from normal_parts.live_evaluate import report


def audit(data, original, isolated):
    list(cell_audit(original, isolated))
    product, axes, threshold, truth, methods = data
    if (
        [product, axes, threshold] != original[:3]
        or truth != original[4]
        or set(methods) != {"size", "42", "7"}
    ):
        raise ValueError("Different cells or photo coverage")
    empty = original[-2]
    for name, source, prefix in [
        ("center", original, "0"),
        ("isolated", isolated, "1"),
    ]:
        for seed in ("42", "7"):
            prior = source[-1][prefix + "_" + seed][1][1]
            for method in ("size", seed):
                _, count, options = methods[method]
                for label, extra in zip(("color", "expanded"), options, strict=True):
                    if (
                        len(extra) > count
                        or not extra.keys() <= truth.keys()
                        or any(v[0] != truth[k] for k, v in extra.items())
                    ):
                        raise ValueError("Invalid change")
                    chosen = prior | extra | empty
                    rows = {p: chosen.get(p, [n, 0, 0]) for p, n in truth.items()}
                    scores = report({product: rows})["all"]
                    yield [
                        name,
                        seed,
                        method,
                        label,
                        *summarize(scores),
                        round(scores["logical_anomalies"]["mean"], 3),
                    ]


if __name__ == "__main__":
    for row in audit(
        load("context_pairs_results.txt")[0],
        load("context_cells_results.txt")[0],
        load("context_cells_isolated.txt")[0],
    ):
        print(*row)

"""Recount missing spatial evidence and additions to empty cell warnings."""

from pathlib import Path

from context_curve_audit import load, previous, supplement
from context_density_audit import summarize
from moving_evidence_audit import baseline
from normal_parts.live_evaluate import report


def prior(seed):
    other = "42" if seed == "7" else "7"
    [tail] = load("context_direction_tail.txt")
    [curve] = load(f"context_curve_{seed}.txt")
    [second] = load(f"context_direction_{other}.txt")
    shared = {k: v for k, v in curve[-1][1].items() if k in second[-1][0]}
    agreed = {
        k: v for k, v in tail[2][seed][2][-1].items() if k in tail[2][other][2][-1]
    }
    product, before = previous(seed)
    alerts = shared | agreed
    return product, supplement(
        before, {k: alerts.get(k, [n, 0, 0]) for k, (n, _, _) in before.items()}
    )


def records(data, truth, labels=("all", "median", "local")):
    if len(data) != len(truth) or {d[0] for d in data} != truth.keys():
        raise ValueError("Different products")
    runs = {}
    for product, actual, models in data:
        if actual != truth[product] or set(models) != {"42", "7"}:
            raise ValueError("Different coverage")
        for seed, (_, limit, variants) in models.items():
            for mode, alerts in zip(labels, variants, strict=True):
                if (
                    limit < 0
                    or not alerts.keys() <= actual.keys()
                    or any(
                        v[0] != actual[k] or not 0 <= v[1] <= min(v[0], v[2])
                        for k, v in alerts.items()
                    )
                ):
                    raise ValueError("Invalid prediction")
                if mode != labels[0] and any(
                    k not in variants[0]
                    or v[1] > variants[0][k][1]
                    or v[2] > variants[0][k][2]
                    for k, v in alerts.items()
                ):
                    raise ValueError("Expanded mask")
                runs.setdefault((seed, mode), {})[product] = {
                    k: alerts.get(k, [n, 0, 0]) for k, n in actual.items()
                }
    return runs


def summary(rows):
    scores = report(rows)["all"]
    return [*summarize(scores), round(scores["logical_anomalies"]["mean"], 3)]


def audit(data):
    truth = baseline(Path("paired_fresh_42.txt").read_text().splitlines())
    for (seed, mode), products in records(data, truth).items():
        for product, rows in products.items():
            yield seed, mode, product, *summary({product: rows})
        yield seed, mode, "pooled", *summary(products)
        name, before = prior(seed)
        if mode == "all":
            yield seed, "prior", "cells", *summary({name: before})
        yield seed, mode, "cells", *summary({name: supplement(before, products[name])})


if __name__ == "__main__":
    for row in audit(load("context_absence_results.txt")):
        print(*row)

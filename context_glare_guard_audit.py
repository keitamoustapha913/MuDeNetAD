"""Validate the restricted masks and measure transfer across all five products."""

from pathlib import Path

import numpy as np

from context_density_audit import summarize, supplement
from context_glare_audit import prior, records
from moving_evidence_audit import baseline, load
from normal_parts.live_evaluate import report


def audit(data):
    truth = baseline(Path("paired_fresh_42.txt").read_text().splitlines())
    before = records(load("context_glare_results.txt"), truth)
    if len(data) != len(truth) or {item[0] for item in data} != truth.keys():
        raise ValueError("Different products")
    for seed in ("0", "42", "7"):
        for index, label in enumerate(("maximum", "margin")):
            products = {}
            for name, (peak, limit), runs in data:
                if np.any(
                    np.asarray(peak, dtype=float) > np.asarray(limit, dtype=float)
                ) or set(runs) != {"0", "42", "7"}:
                    raise ValueError("Invalid comparison")
                ref = before[seed, "both"][name] if index == 0 else runs[seed][0]
                alerts = runs[seed][index]
                for k, (n, h, a) in alerts.items():
                    if (
                        k not in ref
                        or n != ref[k][0]
                        or h > ref[k][1]
                        or a > ref[k][2]
                        or a - h > ref[k][2] - ref[k][1]
                    ):
                        raise ValueError("Expanded warning")
                products[name] = {
                    k: alerts.get(k, [n, 0, 0]) for k, n in truth[name].items()
                }
            result = report(products)
            for name, row in result["products"].items():
                yield seed, label, name, *summarize(row)
            yield seed, label, "all", *summarize(result["all"])
            for s in ("42", "7") if seed == "0" else (seed,):
                name, previous = prior(s)
                updated = supplement(products[name], previous)
                yield (
                    seed,
                    label,
                    "priority" + s,
                    *summarize(report({name: updated})["all"]),
                )


if __name__ == "__main__":
    for variant in ("guard", "all", "usable"):
        for row in audit(load(f"context_glare_{variant}_results.txt")):
            print(variant, *row)

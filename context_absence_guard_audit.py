"""Verify repeated fits and measure region confirmation on all products."""

from pathlib import Path

from context_absence_audit import prior, records, summary
from context_density_audit import supplement
from moving_evidence_audit import baseline, load


def audit(data):
    truth = baseline(Path("paired_fresh_42.txt").read_text().splitlines())
    reference = records(load("context_absence_results.txt"), truth)
    repeated = records(
        [(name, truth[name], runs) for name, runs in data],
        truth,
        ("original", "peak", "mass"),
    )
    for seed in ("42", "7"):
        repeated[seed, "joint"] = {
            product: {
                k: v if repeated[seed, "mass"][product][k][2] else [v[0], 0, 0]
                for k, v in photos.items()
            }
            for product, photos in repeated[seed, "peak"].items()
        }
    for (seed, method), products in repeated.items():
        name, before = prior(seed)
        if method == "original":
            if products != reference[seed, "local"]:
                raise ValueError("Different initial masks")
            continue
        for product, rows in products.items():
            yield seed, method, product, *summary({product: rows})
        yield seed, method, "pooled", *summary(products)
        yield (
            seed,
            method,
            "cells",
            *summary({name: supplement(before, products[name])}),
        )


if __name__ == "__main__":
    for row in audit(load("context_spatial_results.txt")):
        print(*row)

"""Measure standalone results across products and added coverage on mobile inventory."""

import json
from pathlib import Path

from moving_erasure_audit import compare
from moving_evidence_audit import baseline, load
from normal_parts.live_evaluate import report


def records(data, reference):
    if len(data) != len(reference) or {row[0] for row in data} != reference.keys():
        raise ValueError("Missing or repeated product")
    result = {name: {} for name in ("42_0", "42_1", "7_0", "7_1")}
    for product, _, _, truth, runs in data:
        if truth != reference[product] or runs.keys() != result.keys():
            raise ValueError("Different annotations or runs")
        for key, (peak, level, rows) in runs.items():
            if (
                peak < level
                or not rows.keys() <= truth.keys()
                or any(
                    n != truth[p] or not 0 <= h <= min(n, a)
                    for p, (n, h, a) in rows.items()
                )
            ):
                raise ValueError("Invalid prediction")
            result[key][product] = {p: rows.get(p, [n, 0, 0]) for p, n in truth.items()}
    return result


def supplement(default, extra):
    if default.keys() != extra.keys() or any(
        default[p][0] != extra[p][0] for p in default
    ):
        raise ValueError("Different evaluation photos")
    return {p: row if row[2] else extra[p] for p, row in default.items()}


def summarize(scores):
    logical, structural, combined = scores.values()
    return [
        logical["overlap"],
        structural["overlap"],
        combined["healthy_alarms"],
        *[
            round(v, 3)
            for v in (
                logical["pooled"],
                structural["pooled"],
                structural["mean"],
                combined["pooled"],
            )
        ],
    ]


def audit(data):
    reference = baseline(Path("paired_fresh_42.txt").read_text().splitlines())
    yield from summarize_runs(records(data, reference))


def summarize_runs(runs):
    inspector = json.loads(Path("moving_inspector_results.txt").read_text())
    review = json.loads(Path("moving_erasure_results.txt").read_text())
    list(compare(inspector, review))
    for key, products in sorted(runs.items()):
        result = report(products)
        for product, scores in result["products"].items():
            yield key, product, *summarize(scores)
        yield key, "all", *summarize(result["all"])
        seed = key.split("_")[0]
        prior = {
            p: review[seed][-1][p].get("confirmed", row)
            for p, row in inspector[seed].items()
        }
        added = supplement(prior, products["screw_bag"])
        yield key, "supplement", *summarize(report({"bags": added})["all"])


if __name__ == "__main__":
    for row in audit(load("context_density_results.txt")):
        print(*row)

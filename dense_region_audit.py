"""Audit predictions and measure opportunity relative to a fixed inspector."""

import json
import sys
from pathlib import Path

from normal_parts.live_evaluate import score


def dice(row):
    n, h, p = row
    return 200 * h / (n + p) if n + p else 100.0


def audit(base, result):
    alerts = result["alerts"]
    if not set(alerts) <= set(base):
        raise ValueError("Unknown image")
    for key, (n, h, p) in alerts.items():
        if p <= 0 or n != base[key][0] or not 0 <= h <= min(n, p):
            raise ValueError("Invalid alert")
    rows = {key: alerts.get(key, (n, 0, 0)) for key, (n, _, _) in base.items()}
    out = {}
    for group in ("logical_anomalies", "structural_anomalies", "combined"):
        observed = score(rows, group)
        if observed != result[group]:
            raise ValueError("Inconsistent saved metrics")
        covered = sum(
            z[0]
            for key, z in alerts.items()
            if group == "combined" or key.startswith(group + "/")
        )
        relevant = [
            k
            for k in alerts
            if base[k][0] and (group == "combined" or k.startswith(group + "/"))
        ]
        changed = {k: dice(alerts[k]) - dice(base[k]) for k in relevant}
        out[group] = {
            "perfect_on_alerted": 200 * covered / (observed["actual_pixels"] + covered),
            "better": sum(v > 0 for v in changed.values()),
            "worse": sum(v < 0 for v in changed.values()),
            "new_overlap": sum(base[k][1] == 0 and alerts[k][1] > 0 for k in relevant),
            "replace_all": score({**base, **alerts}, group)["pooled"],
        }
    return out


def compare(reference, report):
    baseline = {}
    with reference.open() as stream:
        summary = json.loads(next(stream))
        for line in stream:
            product, key, *triple = line.split()
            rows = baseline.setdefault(product, {})
            if key in rows:
                raise ValueError("Duplicate baseline image")
            rows[key] = list(map(int, triple))
    if summary["seed"] != 42 or set(baseline) != set(summary["products"]):
        raise ValueError("Expected complete seed 42 reference")
    for product, records in baseline.items():
        for group in ("logical_anomalies", "structural_anomalies", "combined"):
            if score(records, group) != summary["products"][product][group]:
                raise ValueError("Reference counts disagree with summary")
    results = {}
    for line in report.read_text().splitlines():
        product, runs = json.loads(line)
        if product in results or set(runs) != {"42", "7"}:
            raise ValueError("Duplicate product or missing seed")
        results[product] = {}
        for seed, views in runs.items():
            if set(views) != {"0.99", "0.995", "0.999"}:
                raise ValueError("Incomplete grid")
            results[product][seed] = {
                q: audit(baseline[product], v) for q, v in views.items()
            }
    if set(results) != set(baseline):
        raise ValueError("Product mismatch")
    return results


if __name__ == "__main__":
    print(json.dumps(compare(*map(Path, sys.argv[1:])), allow_nan=False))

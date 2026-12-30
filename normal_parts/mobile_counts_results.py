"""Audit mobile inventory predictions together with the existing appearance branch."""

import argparse
import json
from pathlib import Path

from .mobile_counts import METHODS
from .multi_vacancy_results import annotations, combine, metrics, singles
from .role_histogram_pairs_results import extend


def merge(base, record):
    candidates = record["images"]
    if not candidates.keys() <= base.keys():
        raise ValueError("Unknown mobile candidate")
    if candidates and ("fit" not in record or record["proposal"][0] < 0.6):
        raise ValueError("Unqualified mobile model")
    result = {}
    for key, (t, masks) in base.items():
        prev = masks[-1]
        truth, extra = candidates.get(key, (t, [[0, 0]] * len(METHODS)))
        if (
            truth != t
            or len(extra) != len(METHODS)
            or any(not 0 <= h <= min(p, t) for h, p in extra)
        ):
            raise ValueError("Invalid pixel counts")
        if extra[2] not in ([0, 0], extra[1]):
            raise ValueError("Guard changed the proposed outline")
        result[key] = (t, [prev] + ([prev] * len(METHODS) if prev[1] else extra))
    return result


def inventory_rows(truth, seed, records):
    prior = singles(seed)
    multiple = json.loads(Path("normal_parts_multi_vacancy_results.json").read_text())[
        str(seed)
    ]
    pairs = json.loads(
        Path("normal_parts_role_histogram_pairs_results.json").read_text()
    )[str(seed)]
    if (
        not truth.keys()
        == prior.keys()
        == multiple.keys()
        == pairs.keys()
        == records.keys()
    ):
        raise ValueError("Product set changed")
    for product, actual in truth.items():
        base = combine(actual, prior[product], multiple[product] or {})
        rows = merge(extend(base, pairs[product]), records[product])
        yield product, rows


def report(truth, seed, records):
    combined = {}

    def summarize(items):
        return {
            group: {
                name: metrics(items, group, i)
                for i, name in enumerate(("appearance", *METHODS))
            }
            for group in ("logical_anomalies", "structural_anomalies", "combined")
        }

    results = {}
    for product, rows in inventory_rows(truth, seed, records):
        results[product] = summarize(rows)
        combined.update({key + "@" + product: row for key, row in rows.items()})
    results["all"] = summarize(combined)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    args = parser.parse_args()
    truth = annotations(args.roots)
    archive = json.loads(Path("normal_parts_mobile_counts_results.json").read_text())
    for seed, rows in archive.items():
        print(seed, json.dumps(report(truth, seed, rows), indent=2))

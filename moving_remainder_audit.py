"""Compare missing inventory signals and alternative location estimates."""

import json
from pathlib import Path

from moving_evidence_audit import baseline, load, trials
from normal_parts.live_evaluate import report


def compare(result):
    _, runs, table = result
    ref = baseline(Path("paired_fresh_42.txt").read_text().splitlines())
    [(product, shortage, old, area)] = trials(
        load("moving_evidence_results.txt"), load("moving_footprint_results.txt"), ref
    )
    [(name, _, row)] = load("moving_balance_results.txt")
    if name != product or set(runs) != {"42", "7"} or table.keys() != old.keys():
        raise ValueError("Incomplete comparison")
    for key, pair in table.items():
        if len(pair) != 2 or any(
            n != old[key][0] or not 0 <= h <= min(n, a) for n, h, a in pair
        ):
            raise ValueError("Invalid annotation or prediction")
    for seed, methods in runs.items():
        prior = (set(shortage["rank"][1]) & set(shortage[seed + "_1"][1])) | set(
            row[4][seed + "_0"][-1]
        )
        if set(methods) != {
            "area",
            "raw",
            "adjusted",
            "raw_joint",
            "adjusted_joint",
            "raw_bright",
            "adjusted_bright",
        }:
            raise ValueError("Incomplete conditions")
        for mode, (_, alerts) in methods.items():
            selected = prior | set(alerts)
            if not selected <= old.keys() or len(set(alerts)) != len(alerts):
                raise ValueError("Unexpected alert")
            for idx, outline in enumerate(["area", "free", "original"]):
                records = {}
                for key, (n, h) in old.items():
                    candidates = [*table[key], [n, h, area]]
                    records[key] = candidates[idx] if key in selected else [n, 0, 0]
                logical, physical, combined = report({product: records})["all"].values()
                yield [
                    seed,
                    mode,
                    outline,
                    logical["overlap"],
                    physical["overlap"],
                    combined["healthy_alarms"],
                    *[
                        round(v, 3)
                        for v in (
                            logical["pooled"],
                            logical["mean"],
                            combined["pooled"],
                        )
                    ],
                ]


if __name__ == "__main__":
    for record in compare(json.loads(Path("moving_remainder_results.txt").read_text())):
        print(*record)

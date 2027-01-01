"""Audit proposed repairs against the prior single-image inspector."""

import json
from pathlib import Path

from normal_parts.live_evaluate import report


def compare(prior, changes):
    if prior.keys() != changes.keys() or set(prior) != {"42", "7"}:
        raise ValueError("Missing or repeated runs")
    for seed, (_, _, _, rows) in changes.items():
        old = prior[seed]
        if rows.keys() != old.keys():
            raise ValueError("Different photo coverage")
        for key, options in rows.items():
            if options and set(options) not in (
                {"whole", "erased"},
                {"whole", "erased", "confirmed", "component"},
            ):
                raise ValueError("Incomplete masks")
            if any(
                n != old[key][0] or not 0 <= h <= min(n, a)
                for n, h, a in options.values()
            ):
                raise ValueError("Different annotation or invalid counts")
        for policy in ("none", "empty", "replace"):
            for name in ("whole", "erased", "confirmed", "component"):
                records = old.copy()
                for key, options in rows.items():
                    if name in options and (
                        policy == "replace" or (policy == "empty" and old[key][2] == 0)
                    ):
                        records[key] = options[name]
                logical, physical, combined = report({"bags": records})["all"].values()
                yield [
                    seed,
                    policy,
                    name,
                    logical["overlap"],
                    physical["overlap"],
                    combined["healthy_alarms"],
                    physical["predicted_pixels"],
                    *[
                        round(v, 3)
                        for v in (
                            logical["pooled"],
                            physical["pooled"],
                            physical["mean"],
                            combined["pooled"],
                        )
                    ],
                ]


if __name__ == "__main__":
    for record in compare(
        json.loads(Path("moving_inspector_results.txt").read_text()),
        json.loads(Path("moving_erasure_results.txt").read_text()),
    ):
        print(*record)

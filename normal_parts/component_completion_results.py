"""Replay candidate shape corrections against the verified pushpin baseline."""

from pathlib import Path

from .connection_progress import updated_rows
from .logical_scan_results import summarize
from .patch_balance_results import read


def replay(rows, stages):
    result = rows.copy()
    for record, mode in stages:
        images = record["images"]
        if images.keys() != rows.keys():
            raise ValueError("Incomplete evaluation")
        for key, (truth, options) in images.items():
            if truth != rows[key][0]:
                raise ValueError("Different ground truth")
            if mode in options:
                result[key] = [truth, *options[mode]]
    return summarize(result)


if __name__ == "__main__":
    missing = read(Path("normal_parts_shape_remainder_results.json.xz"))
    tint = read(Path("normal_parts_tinted_shape_results.json.xz"))
    for seed, products in updated_rows(Path(".")).items():
        for mode in ("0.5_deep", "0.5_core"):
            scores = replay(
                products["pushpins"],
                [(missing[seed], mode), (tint[seed], "distinct_0.6_0.1")],
            )
            print(seed, mode, scores["structural_anomalies"], scores["clean"])

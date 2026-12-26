"""Audit local damage decisions against the original joint masks."""

from pathlib import Path

import numpy as np

from .agreement_stability import estimate
from .substance_results import read, summarize
from .verified_pair_results import validate


def audit(data, reference):
    low, mid, high = data["limits"]
    if not np.isfinite([low, mid, high]).all() or not low <= mid <= high:
        raise ValueError("Invalid normal calibration")
    if len(data["groups"]) != 2:
        raise ValueError("Missing comparison")
    for start, group in zip((0, 6), data["groups"], strict=True):
        if group.keys() != {"vote", "add", "trim", "decide", "adjust"} or any(
            rows.keys() != reference.keys() for rows in group.values()
        ):
            raise ValueError("Missing results")
        for key, item in reference.items():
            baseline = estimate(item, np.arange(start, start + 6)[None, :])[0].tolist()
            if baseline != group["vote"][key]:
                raise ValueError("Original vote mismatch")
            ids, neg, pos = np.asarray(item)
            codes = (ids >> start) & 63

            def components(row):
                return np.array([row[1], row[2] - row[1]])

            for rows in group.values():
                row = rows[key]
                validate(row, baseline[0])
                for count, values in zip(components(row), (pos, neg), strict=True):
                    if (
                        not values[codes == 63].sum()
                        <= count
                        <= values[codes != 0].sum()
                    ):
                        raise ValueError("Changed unanimous pixels")
            vote, add, trim, decide, adjust = [
                components(group[m][key])
                for m in ("vote", "add", "trim", "decide", "adjust")
            ]
            if (
                (trim > vote).any()
                or (vote > add).any()
                or (decide < add - vote).any()
                or not np.array_equal(adjust, trim + add - vote)
            ):
                raise ValueError("Invalid local edits")
        yield {name: summarize(rows) for name, rows in group.items()}


if __name__ == "__main__":
    reference = read(Path("normal_parts_twelve_votes.json.xz"))
    for s in (42, 7, 13):
        for i, group in enumerate(
            audit(read(Path(f"normal_parts_local_ballot_{s}.json.xz")), reference)
        ):
            for name, r in group.items():
                a = r["structural_anomalies"]
                print(
                    s,
                    i,
                    name,
                    *(
                        round(r[k]["dice"], 3)
                        for k in (
                            "logical_anomalies",
                            "structural_anomalies",
                            "combined",
                        )
                    ),
                    round(a["mean"], 3),
                    a["misses"],
                    r["clean"],
                )

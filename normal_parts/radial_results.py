"""Recount radial candidate comparisons without fitting on test annotations."""

import json
from pathlib import Path

from .edge_progress import comparison
from .substance_results import read, summarize
from .verified_pair_results import validate


def replay(old, records, seed, level, scale, mode):
    result = old.copy()
    for k, candidates in records.items():
        valid = []
        for width, iou, conf, band, grow, limits in candidates:
            if width not in (10, 20, 40) or not 0.25 <= iou <= 1 or len(limits) != 3:
                raise ValueError("Invalid outline")
            if conf.keys() != {"42", "7", "13", "31"} or any(
                not 0 <= p <= 1 for p in conf.values()
            ):
                raise ValueError("Missing or invalid confidence")
            for counts in (band, grow, *limits):
                validate(counts, old[k][0])
            for a, b in zip([band, *limits], [*limits, grow], strict=True):
                if not 0 <= b[1] - a[1] <= b[2] - a[2]:
                    raise ValueError("Inconsistent nested outlines")
            if (
                grow[2] == 0
                or abs((old[k][2] + band[2] - grow[2]) / grow[2] - iou) > 1e-8
            ):
                raise ValueError("Inconsistent outline agreement")
            if width == scale and iou >= level and (seed is None or conf[seed] > 0.5):
                valid.append((iou, [band, grow, *limits][mode]))
        if valid:
            result[k] = max(valid, key=lambda item: item[0])[1]
    return result


if __name__ == "__main__":
    data = read(Path("normal_parts_radial_check.json.xz"))
    for s, rows in comparison(Path("."))[0].items():
        for level in (0.25, 0.4, 0.5, 0.6, 0.7):
            for seed in (None, s):
                for scale in (10, 20, 40):
                    scores = []
                    for mode in range(5):
                        r = replay(rows, data[s], seed, level, scale, mode)
                        q = summarize(r)["structural_anomalies"]
                        scores.append([round(q["dice"], 3), round(q["mean"], 3)])
                    print(s, level, seed, scale, json.dumps(scores))

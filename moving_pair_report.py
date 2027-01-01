"""Recount new warnings using only healthy validation conflicts to set limits."""

import base64
import json
import zlib
from pathlib import Path

from moving_modes_report import baseline, summary, update


def review(rows, name):
    limit = max(
        (
            v.get(name, [0])[0]
            for k, v in rows.items()
            if k.startswith("validation/good/")
        ),
        default=0,
    )
    proposals = {}
    for k, row in rows.items():
        scores = {}
        if name in row:
            value, counts = row[name]
            scores["raw"] = counts
            if value > limit:
                scores["calibrated"] = counts
        proposals[k] = scores
    return limit, proposals


def archive():
    stats, rows = json.loads(
        zlib.decompress(base64.b64decode(Path("moving_pair_results.txt").read_bytes()))
    )
    return stats, rows


def records():
    stats, rows = archive()
    for seed in (42, 7):
        base = baseline(seed)
        for group in ("pair", "random"):
            name = group + str(seed)
            limit, proposals = review(rows, name)
            for mode in ("raw", "calibrated"):
                revised, alarms = update(base, proposals, mode)
                yield name, stats[name][0], mode, limit, alarms, summary(revised)


if __name__ == "__main__":
    for record in records():
        print(*record)

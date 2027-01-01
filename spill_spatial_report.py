"""Replay the comparison on verified counts for both groups of four masks."""

import json
from pathlib import Path

from spill_object_report import metrics, starting
from spill_spatial import decide


def audit():
    tables = starting()
    data = json.loads(Path("spill_spatial_context.txt").read_text())
    name, _, (_, groups) = json.loads(Path("spill_identity_42.txt").read_text())
    table = tables[name]
    for i, (_, group) in enumerate(groups):
        if group.keys() != {k for k, (_, rows) in data.items() if rows[i] is not None}:
            raise ValueError("Incomplete coverage")
        for minimum, context in [
            (t, c) for t in (0, 0.5, 0.6, 0.7, 0.75, 0.8, 0.9, 1) for c in (True, False)
        ]:
            changes = {}
            for k, (counts, ratio, *_) in group.items():
                prior, rows = data[k]
                area, agreement, overlap, panel = rows[i]
                if (
                    prior != table[k][2]
                    or counts[0] != table[k][0]
                    or counts[2] != area
                    or ratio != agreement
                    or len(panel) != 2
                ):
                    raise ValueError("Mismatched mask")
                if decide(prior, area, overlap, panel, minimum, context):
                    changes[k] = counts
            yield (
                i,
                minimum,
                context,
                sorted(changes),
                *metrics(tables | {name: table | changes}, name),
            )


if __name__ == "__main__":
    for row in audit():
        print(*row)

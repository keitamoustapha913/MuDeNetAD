"""Recount decisions using the saved two-vote masks and their agreement."""

import json
from pathlib import Path

import numpy as np

from spill_gain import fit, gain
from spill_object_report import metrics, starting


def audit():
    tables = starting()
    name, seed, (_, groups) = json.loads(Path("spill_identity_42.txt").read_text())
    table = tables[name]
    if seed != 42 or len(groups) != 2 or len(table) != 275:
        raise ValueError("Unexpected baseline")
    for mode, relative, coupled in [
        ("ratio", False, False),
        ("reference", True, False),
        ("coupled", True, True),
    ]:
        models = {
            s: fit(s, relative=relative, coupled=coupled) for s in (42, 7, 13, 29)
        }
        for i, (bounds, rows) in enumerate(groups):
            reference = np.sqrt(bounds[0] * bounds[1]) if relative else None
            scores = {s: {} for s in models}
            for k, ((n, h, p), agreement, *_) in rows.items():
                actual, _, prior = table[k]
                if n != actual or not 0 <= h <= min(n, p):
                    raise ValueError("Inconsistent proposal")
                if prior:
                    for s, net in models.items():
                        scores[s][k] = gain(net, prior, p, agreement, reference)
            for s, values in list(scores.items()) + [
                (
                    "median",
                    {
                        k: float(np.median([v[k] for v in scores.values()]))
                        for k in scores[42]
                    },
                )
            ]:
                updates = {k: rows[k][0] for k, v in values.items() if v > 0}
                yield (
                    mode,
                    i,
                    s,
                    sorted(updates),
                    *metrics(tables | {name: table | updates}, name),
                )


if __name__ == "__main__":
    for row in audit():
        print(*row)

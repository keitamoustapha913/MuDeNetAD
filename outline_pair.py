"""Combine independent reviews of empty and nonempty baseline masks."""

import json
import sys
from pathlib import Path

from extent_audit import audit as extent_audit
from extent_review import ExtentReview
from normal_parts.live_evaluate import report
from shifted_context import ShiftedReview
from shifted_context_audit import audit as shifted_audit


class OutlinePair:
    def __init__(self, train, valid):
        self.extent = ExtentReview(train, valid)
        self.shifted = ShiftedReview(
            train, valid, nets=[net for net, _ in self.extent.context.models]
        )

    def review(self, image, base):
        method = self.extent if base.any() else self.shifted
        return method.review(image, base)


def combine(rows, extent, shifted):
    if any(not rows[k][2] for k in extent) or any(rows[k][2] for k in shifted):
        raise ValueError("Updates target the wrong baseline state")
    return rows | extent | shifted


def replay(reference, outlines, context, extent, dense, shifted):
    changes = extent_audit(reference, outlines, context, extent)["supported42"]
    missed = shifted_audit(reference, dense, shifted)
    base = {}
    for line in reference.read_text().splitlines()[1:]:
        product, key, *counts = line.split()
        base.setdefault(product, {})[key] = list(map(int, counts))
    return report(
        {
            p: combine(rows, changes[p]["changes"], missed[p]["extended"]["changes"])
            for p, rows in base.items()
        }
    )


if __name__ == "__main__":
    print(json.dumps(replay(*map(Path, sys.argv[1:])), allow_nan=False))

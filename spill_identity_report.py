"""Recount conditional expansion on the two original segmentation groups."""

import json
from pathlib import Path

from spill_identity import accept
from spill_object_report import metrics, starting


def changes(table, record, limits, mode):
    bounds, rows = record
    if (
        not rows.keys() <= table.keys()
        or not 0 < bounds[0] <= bounds[1]
        or limits[0] > limits[1]
    ):
        raise ValueError("Invalid proposal record")
    result = {}
    for k, (counts, agreement, whole, core) in rows.items():
        n, h, p = counts
        prior = table[k]
        if (
            n != prior[0]
            or not 0 <= h <= min(n, p)
            or not 0 <= agreement <= 1
            or bool(agreement) != (core is not None)
        ):
            raise ValueError("Invalid proposed region")
        if accept(prior[2], p, bounds, agreement, whole, core, limits, mode):
            result[k] = counts
    return result


def audit():
    tables = starting()
    for s in (42, 7, 13, 29):
        product, seed, (limits, groups) = json.loads(
            Path(f"spill_identity_{s}.txt").read_text()
        )
        if seed != s or len(groups) != 2:
            raise ValueError("Different configuration")
        for idx, data in enumerate(groups):
            for mode in (
                "large",
                "appearance",
                "expand",
                "agreement",
                "whole95",
                "whole_max",
                "core95",
                "core_max",
            ):
                updates = changes(tables[product], data, limits, mode)
                revised = tables | {product: tables[product] | updates}
                yield seed, idx, mode, sorted(updates), *metrics(revised, product)


if __name__ == "__main__":
    for row in audit():
        print(*row)

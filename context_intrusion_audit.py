"""Recompute the cost of replacing existing cell outlines."""

import json
from pathlib import Path

from context_absence_audit import summary
from context_intrusion import comparable


def replace(data, proposals, level, guarded):
    product, _, total, limit, alerts = proposals
    if (
        product != data[0]
        or total != len(data[-1])
        or not alerts.keys() <= data[-1].keys()
        or not 0 <= limit
    ):
        raise ValueError("Inconsistent coverage")
    result = {}
    changed = []
    for key, (route, variants) in data[-1].items():
        old = variants[0]
        result[key] = old
        if key not in alerts:
            continue
        options = alerts[key]
        if len(options) != 3 or any(
            n != old[0] or not 0 <= h <= min(n, p) for n, h, p in options
        ):
            raise ValueError("Inconsistent overlap")
        new = options[level]
        if route == "cells" and (not guarded or comparable(route, old[2], new[2])):
            result[key] = new
            changed.append(key)
    return result, changed


def audit():
    for seed, pair in ((42, 42), (7, 42), (13, 13), (29, 13)):
        data = json.loads(Path(f"context_chip_live_{seed}.txt").read_text())
        for tag in (str(seed), f"pair_{pair}"):
            proposals = json.loads(Path(f"context_intrusion_{tag}.txt").read_text())
            if (
                proposals[1]
                != (seed if tag.isdecimal() else ([42, 7] if pair == 42 else [13, 29]))
                or data[1] != seed
            ):
                raise ValueError("Wrong seed")
            for guarded in (False, True):
                for i in range(3):
                    rows, changed = replace(data, proposals, i, guarded)
                    yield seed, tag, guarded, i, len(changed), *summary({data[0]: rows})


if __name__ == "__main__":
    for row in audit():
        print(*row)

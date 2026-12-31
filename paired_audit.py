"""Audit per-image changes and summarize both columns of a paired export."""

import json
import sys
from pathlib import Path

from normal_parts.live_evaluate import report


def compare(path, reference):
    with reference.open() as stream:
        summary = json.loads(next(stream))
        expected = {}
        for line in stream:
            product, key, *counts = line.split()
            if (product, key) in expected:
                raise ValueError("Duplicate reference")
            expected[product, key] = list(map(int, counts))
    base, updated = {}, {}
    changes = {}
    differences = 0
    for line in path.read_text().splitlines():
        product, key, *counts = line.split()
        n, h, p, h2, p2 = map(int, counts)
        old = expected.pop((product, key))
        differences += old != [n, h, p]
        if old[0] != n:
            raise ValueError("Different annotations")
        base.setdefault(product, {})[key] = [n, h, p]
        updated.setdefault(product, {})[key] = [n, h2, p2]
        if not n and p != p2:
            changes[product + "/" + key] = int(p2 < p) - int(p2 > p)
        elif (h, p) != (h2, p2):
            diff = h2 * (n + p) - h * (n + p2)
            changes[product + "/" + key] = int(diff > 0) - int(diff < 0)
    if expected:
        raise ValueError("Missing comparisons")
    a, b = report(base), report(updated)
    if set(a["products"]) != set(summary["products"]):
        raise ValueError("Mismatched products")
    return {
        "base_triples_different_from_reference": differences,
        "base": a,
        "integrated": b,
        "changes": changes,
    }


if __name__ == "__main__":
    print(json.dumps(compare(*map(Path, sys.argv[1:])), allow_nan=False))

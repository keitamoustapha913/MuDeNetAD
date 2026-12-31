"""Recompute movement errors from a complete collection-by-collection comparison."""

import json
import sys
from pathlib import Path


def summarize(archive):
    products = {}
    totals = {}
    for line in archive.read_text().splitlines():
        product, payload = line.split(" ", 1)
        if product in products:
            raise ValueError(f"Duplicate product {product}")
        records = json.loads(payload)
        if set(records) != {"center", "reverse", "full", "joint"}:
            raise ValueError(f"Incomplete comparison for {product}")
        pairs = records["center"]["equal"]["pairs"]
        products[product] = pairs
        for mode, models in records.items():
            if set(models) != {"equal", "42", "7"}:
                raise ValueError("Missing score model")
            for name, m in models.items():
                if (
                    m["pairs"] != pairs
                    or not 0 <= m["within_two"] <= pairs
                    or pairs <= 0
                ):
                    raise ValueError(f"Inconsistent trial counts for {product}")
                row = totals.setdefault((mode, name), [0, 0, 0.0, 0.0])
                row[0] += m["within_two"]
                row[1] += pairs
                row[2] += m["relative_mae"] * pairs
                row[3] += m["absolute_mae"] * pairs
    if len(products) < 2:
        raise ValueError("Need multiple collections")
    return {
        f"{mode} {name}": (hits, n, rel / n, absolute / n)
        for (mode, name), (hits, n, rel, absolute) in totals.items()
    }


if __name__ == "__main__":
    print(json.dumps(summarize(Path(sys.argv[1])), indent=2, allow_nan=False))

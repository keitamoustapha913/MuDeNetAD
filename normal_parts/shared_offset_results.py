"""Average center errors over products, giving each product equal weight."""

import argparse
import json
import math
from pathlib import Path

METHODS = ("none", "peak", "soft", "ridge", "shared", "held")
TASKS = ("validation", "test", "camera")


def summarize(products):
    result = {}
    if not products:
        raise ValueError("Missing products")
    for task in TASKS:
        errors = []
        for product in products.values():
            group = product[task]
            if (
                group["count"] <= 0
                or product["queries"] <= 0
                or not product["radius"] > 0
            ):
                raise ValueError("No landmark examples")
            data = group["errors"]
            if set(data) != set(METHODS) or any(
                len(v) != 3
                or not all(math.isfinite(x) and x >= 0 for x in v)
                or v[1] > v[2]
                for v in data.values()
            ):
                raise ValueError("Invalid error distribution")
            errors.append(data)
        result[task] = {m: sum(d[m][0] for d in errors) / len(errors) for m in METHODS}
    return result


def run(root, directory=None):
    if directory:
        archive = {
            s: json.loads((directory / f"{s}.json").read_text()) for s in ("42", "7")
        }
    else:
        archive = json.loads(
            (root / "normal_parts_shared_offset_results.json").read_text()
        )
    baseline = json.loads(
        (root / "normal_parts_composition_benchmark_results.json").read_text()
    )["summary"]
    if set(archive) != {"42", "7"} or any(
        products.keys() != baseline.keys() for products in archive.values()
    ):
        raise ValueError("Different product sets")
    reports = {s: summarize(products) for s, products in archive.items()}
    return archive if directory else reports


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, nargs="?")
    args = parser.parse_args()
    print(
        json.dumps(
            run(Path("."), args.directory), allow_nan=False, separators=(",", ":")
        )
    )

"""Combine complete five-product runs after independent count checks."""

import argparse
import json
from pathlib import Path

from .component_context_check import expected
from .logical_scan_results import summarize


def collect(directory, root):
    reports = {}
    for product, pairs in expected(root).items():
        reports[product] = {}
        for seed, rows in pairs.items():
            path = directory / f"{product}_{seed}.json"
            metrics = json.loads(path.read_text())
            if metrics != summarize(rows):
                raise ValueError(f"Different metrics at {product}/{seed}")
            reports[product][seed] = {"images": len(rows), "report": metrics}
    return reports


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--root", type=Path, default=Path("."))
    args = parser.parse_args()
    print(json.dumps(collect(args.directory, args.root), indent=2, allow_nan=False))

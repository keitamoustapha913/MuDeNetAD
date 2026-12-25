"""Audit patch clustering sensitivity separately from whole-detector refits."""

import argparse
import json
import lzma
from pathlib import Path

from .region_substitution_results import previous, replay

SEEDS = (42, 7, 0, 1, 11, 123)


def audit(record, pairs):
    if record is None:
        return None
    selected = {
        k: v["supported"] for k, v in record["images"].items() if "supported" in v
    }
    sparse = {"images": {k: {"supported": v} for k, v in selected.items()}}
    return {
        "proposals": selected,
        "changes": {
            s: replay(rows, sparse, ["supported"])["supported"]["changes"]
            for s, rows in pairs.items()
        },
    }


def collect(directory, root):
    base = previous(root)

    def read(stem):
        with lzma.open(directory / (stem + ".xz")) as f:
            return json.load(f)

    controls = {
        str(s): json.loads((directory / f"features_{s}.json").read_text())
        for s in (123, 42, 7)
    }
    sensitivity = {}
    for s in SEEDS:
        sensitivity[str(s)] = {
            str(n): audit(read(f"breakfast_box_{s}_{n}"), base["breakfast_box"])
            for n in (3, 12)
        }
    others = {
        name: {seed: audit(read(f"{name}_{seed}_12"), pairs) for seed in pairs}
        for name, pairs in base.items()
        if name != "breakfast_box"
    }
    return {
        "fixed_features": controls,
        "breakfast_box": sensitivity,
        "other_products": others,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    print(
        json.dumps(
            collect(args.directory, Path(".")), allow_nan=False, separators=(",", ":")
        )
    )

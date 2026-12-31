"""Export a complete verified live comparison to per-image counts."""

import argparse
import json
from pathlib import Path

from paired_live import checked, identity, summarize


def export(roots, seed, folder):
    roots = [r.resolve() for r in roots]
    tag, products = identity(roots, seed)
    if (folder / "identity").read_bytes() != tag or len(
        {r.name for r in roots}
    ) != len(roots):
        raise ValueError("Mismatched experiment")
    results = {}
    lines = []
    for i, root in enumerate(roots):
        payload = json.loads(checked(folder / f"product-{i}.json", tag))
        if list(payload["rows"]) != products[i]["keys"]:
            raise ValueError("Missing or reordered images")
        changes = dict(payload["changed"])
        if not changes.keys() <= payload["rows"].keys() or len(changes) != len(
            payload["changed"]
        ):
            raise ValueError("Invalid change records")
        for key, rows in payload["rows"].items():
            if len(rows) != 5 or any(row[0] != rows[0][0] for row in rows):
                raise ValueError("Inconsistent annotations")
            if any(
                row != rows[0] and j not in changes.get(key, [])
                for j, row in enumerate(rows)
            ):
                raise ValueError("Missing mask change")
            lines.append(" ".join(map(str, [root.name, key, *rows[0], *rows[-1][1:]])))
        results[root.name] = payload
    summarize(results)
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("seed", type=int)
    parser.add_argument("roots", nargs="+", type=Path)
    args = parser.parse_args()
    print(export(args.roots, args.seed, args.folder), end="")

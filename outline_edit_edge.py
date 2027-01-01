"""Recount changes supported by boundary membership, patch scores and matching."""

import json
from pathlib import Path

from outline_edit_report import compare, load, records, report, show


def load_edges(seed, base):
    masks = load(seed, base)
    data = {}
    for i in range(5):
        name, s, count, rows = json.loads(
            Path(f"outline_edit_edge_{seed}_{i}.txt").read_text()
        )
        if (
            s != seed
            or name in data
            or count != len(base[name])
            or not rows.keys() <= base[name].keys()
        ):
            raise ValueError("Invalid collection")
        changes = {}
        for k, delta in rows.items():
            n, h, p = base[name][k]
            if not p or len(delta) != 8 or not all(type(v) is int for v in delta):
                raise ValueError("Invalid edit record")
            variants = {}
            for j, mode in enumerate(("strict", "both", "strict_vote", "both_vote")):
                hit, size = h + delta[2 * j], p + delta[2 * j + 1]
                if not 0 <= hit <= min(n, size) or not size:
                    raise ValueError("Impossible overlap")
                if (hit, size) == (h, p):
                    continue
                variants[mode] = [n, hit, size]
                if mode.endswith("_vote"):
                    if k not in masks[name]:
                        raise ValueError("No second outline")
                    if "match" in masks[name][k]:
                        variants[mode + "_match"] = variants[mode]
            changes[k] = variants
        data[name] = changes
    return data


def audit():
    base = records(42)
    for seed in (42, 7):
        data = load_edges(seed, base)
        for policy in ("strict", "both"):
            for suffix in ("", "_vote", "_vote_match"):
                mode = policy + suffix
                summary, stats = compare(base, data, mode)
                yield seed, mode, summary, stats


if __name__ == "__main__":
    print("original", show(report(records(42))["all"]))
    for seed, mode, summary, stats in audit():
        counts = [
            [sum(s[kind][i] for s in stats.values()) for i in range(3)]
            for kind in next(iter(stats.values()))
        ]
        print(seed, mode, show(summary["all"]), summary["passed"], counts)

"""Check that the two training treatments use matched diagnostic controls."""

import json
from pathlib import Path


def load(path):
    rows = list(map(json.loads, Path(path).read_text().splitlines()))
    data = {(s, p): (n, m) for s, p, n, m in rows}
    counts = {}
    for line in Path("paired_fresh_42.txt").read_text().splitlines():
        p, key, *_ = line.split()
        if key.startswith("structural_anomalies/"):
            counts[p] = counts.get(p, 0) + 1
    counts["all"] = sum(counts.values())
    if len(rows) != 12 or {k: v[0] for k, v in data.items()} != {
        (s, p): n for s in (42, 7) for p, n in counts.items()
    }:
        raise ValueError("Incomplete diagnostic")
    for seed in [42, 7]:
        for group in ("first", "last", "core", "intact"):
            total = data[seed, "all"][1][group]
            parts = [data[seed, p] for p in counts if p != "all"]
            for i, score in enumerate(total[0]):
                avg = sum(n * m[group][0][i] for n, m in parts) / counts["all"]
                if abs(avg - score) > 0.000011:
                    raise ValueError("Inconsistent mean")
            if any(sum(m[group][i] for _, m in parts) != total[i] for i in [1, 2, 3]):
                raise ValueError("Inconsistent counts")
    return data


def compare(original, paired):
    for k, (_, rows) in original.items():
        for group, (a, _, _, changed) in rows.items():
            b, wins, losses, other = paired[k][1][group]
            if a[:2] != b[:2] or changed != other:
                raise ValueError("Control mismatch")
            if k[1] == "all":
                print(
                    k[0], group, a[2], b[2], round(b[2] - a[2], 3), wins, losses, b[4]
                )


if __name__ == "__main__":
    compare(
        load("completion_transfer_results.txt"), load("completion_paired_results.txt")
    )

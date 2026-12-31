"""Use annotations only to bound gains from editing existing physical warnings."""

from collections import defaultdict
from pathlib import Path
from statistics import mean


def bounds(n, h, a):
    if not (n > 0 and 0 <= h <= min(n, a)):
        raise ValueError("Invalid physical mask counts")
    dice = 2 * h / (n + a)
    if not h:
        return dice, 0.0, 0.0, 1.0
    # Retain every false positive when filling all omissions. Retain every
    # false negative when deleting all erroneous pixels.
    grow = 2 * n / (2 * n + a - h)
    trim = 2 * h / (n + h)
    return dice, grow - dice, trim - dice, 0.0


def read(lines):
    rows = {}
    for line in lines:
        product, key, n, _, _, h, a = line.split()
        if not key.startswith("structural_anomalies/"):
            continue
        if (product, key) in rows:
            raise ValueError("Duplicate physical case")
        rows[product, key] = tuple(map(int, (n, h, a)))
    return rows


def summarize(left, right):
    if left.keys() != right.keys() or any(v[0] != right[k][0] for k, v in left.items()):
        raise ValueError("Unpaired annotations")
    groups = defaultdict(list)
    for k in left:
        pair = [bounds(*r[k]) for r in (left, right)]
        groups[k[0]].append(pair)
        groups["all"].append(pair)
    for p, rows in groups.items():
        # For each edit direction, report the smaller gain on each paired photo.
        stable = [tuple(map(min, zip(*pair))) for pair in rows]
        shared = [mean(v) * 100 for v in zip(*stable)]
        individual = [[100 * mean(col) for col in zip(*run)] for run in zip(*rows)]
        yield p, len(rows), individual, shared[1:]


if __name__ == "__main__":
    runs = [
        read(Path(f"paired_fresh_{seed}.txt").read_text().splitlines())
        for seed in (42, 7)
    ]
    if any(len(r) != 432 for r in runs):
        raise ValueError("Incomplete physical evaluation")
    for p, n, individual, shared in summarize(*runs):
        print(
            p,
            n,
            [[round(x, 3) for x in row] for row in individual],
            [round(x, 3) for x in shared],
        )

"""Reconcile region fits and compare real defect localization with masked prediction."""

from pathlib import Path

from masked_inventory_audit import summarize
from masked_partition_audit import load

NAMES = ("local", "local_grown", "global", "global_grown")


def groups():
    refs = {
        "square": load("masked_excess_results.txt"),
        "learned": [
            r for m, _, r in load("masked_ablation_results.txt") if m == "learned"
        ],
    }
    samples = {
        p: load("count_repair_" + p + ".txt") for p in {r[0] for r in refs["square"]}
    }
    if len(samples) != 5 or any(len(v) != 4 for v in samples.values()):
        raise ValueError("Missing fit")
    for mode, start in [("learned", 0), ("square", 2)]:
        result = []
        for old in refs[mode]:
            name, seed = old[:2]
            row = samples[name][start + (42, 7).index(seed)]
            if (
                old[:5] != row[:5]
                or row[5][::2] != row[5][1::2]
                or set(row[6]) != set(NAMES)
            ):
                raise ValueError("Different fit or thresholds")
            for method in ("local", "global"):
                for category, original in row[6][method].items():
                    grown = row[6][method + "_grown"][category]
                    if any(original[i] != grown[i] for i in [0, 1, 5, 6, 8]) or any(
                        original[i] > grown[i] for i in [2, 3, 4]
                    ):
                        raise ValueError("Growth removed pixels or changed alarms")
            merged = {**row[6], "excess_grown": old[6]["excess_grown"]}
            result.append([*row[:6], merged])
        yield mode, result


def audit():
    lines = Path("paired_fresh_42.txt").read_text().splitlines()
    for mode, rows in groups():
        for record in summarize(rows, lines, methods=(*NAMES, "excess_grown")):
            yield [mode, *record]


def intervention_scores():
    for ref in load("masked_inventory_results.txt"):
        name, seed, _, size = ref[:4]
        trials = load("repair_pairs_" + name + ".txt")
        if len(trials) != 2:
            raise ValueError("Missing intervention")
        product, s, local, context = trials[(42, 7).index(seed)]
        n, w, t, before, after = context
        if (
            (name, seed) != (product, s)
            or local[:3] != [size * 16, 0, size * 16]
            or local[3] != local[4]
            or n != size * 16
            or not 0 <= w <= w + t <= n
            or not 0 <= before <= 1
            or not 0 <= after <= 1
        ):
            raise ValueError("Invalid intervention")
        yield (
            name,
            seed,
            round(100 * (w + 0.5 * t) / n, 3),
            round(100 * (after - before), 3),
        )


if __name__ == "__main__":
    for record in intervention_scores():
        print(*record)
    for record in audit():
        print(*record)

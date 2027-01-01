"""Cross-check held-out breakfast results and summarize class-balanced accuracy."""

import json
from pathlib import Path

import numpy as np


def audit(shift=0.5):
    result = {}
    for seed in (42, 7, 13, 29):
        comparisons = [
            json.loads(line)
            for line in Path(f"outline_correspondence_{seed}.txt")
            .read_text()
            .splitlines()
        ]
        records = [
            json.loads(line)
            for line in Path(f"outline_transfer_{seed}.txt").read_text().splitlines()
        ]
        records = [r for r in records if r[1] == shift]
        if (
            len(records) != 5
            or len({r[2] for r in records}) != 5
            or len(comparisons) != 4
        ):
            raise ValueError("Missing comparisons")
        for s, jitter, name, n, totals, counts in records:
            observed = np.asarray(counts)
            if (
                s != seed
                or jitter != shift
                or min(totals) <= 0
                or observed.shape != (3, 2)
                or (observed < 0).any()
                or (observed > totals).any()
            ):
                raise ValueError("Invalid validation counts")
            rates = observed / totals
            if name == "breakfast_box" and shift == 0.5:
                for i in range(2):
                    a, b, mode, rich, train_size, scores, _ = comparisons[i]
                    if (a, b, mode, rich, train_size) != (
                        seed,
                        jitter,
                        "transfer",
                        bool(i),
                        n,
                    ) or scores[name] != [round(float(x), 4) for x in rates[i]]:
                        raise ValueError("Mismatch with independent fit")
            result.setdefault(name, []).append(rates.mean(axis=1))
    if (
        len(result) != 5
        or "breakfast_box" not in result
        or any(len(v) != 4 for v in result.values())
    ):
        raise ValueError("Inconsistent held-out categories")
    return {k: np.stack(v) for k, v in result.items()}


if __name__ == "__main__":
    for shift in (0.5, 1.0):
        data = audit(shift)
        for name, rows in data.items():
            print(shift, name, rows.mean(0) * 100, int((rows[:, 1] > rows[:, 2]).sum()))
        print("macro", np.stack(list(data.values())).mean((0, 1)) * 100)

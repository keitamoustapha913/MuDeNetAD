"""Find persistent physical misses and errors shared by all fitted inspectors."""

from context_complete_cells_audit import audit
from moving_evidence_audit import load


def compare(runs):
    if not runs or any(r.keys() != runs[0].keys() for r in runs):
        raise ValueError("Different photographs")
    rows = []
    for key in runs[0]:
        if not key.startswith("structural_anomalies/"):
            continue
        records = [r[key] for r in runs]
        if len({v[0] for _, v in records}) != 1:
            raise ValueError("Different annotations")
        errors = [n + p - 2 * h for _, (n, h, p) in records]
        reached = sum(h > 0 for _, (_, h, _) in records)
        rows.append((min(errors), max(errors), reached, key, [r for r, _ in records]))
    return sorted(rows, reverse=True)


if __name__ == "__main__":
    list(audit())
    runs = [load(f"context_complete_cells_{s}.txt")[0][-1] for s in (42, 7, 13, 29)]
    result = compare(runs)
    print(
        "Reached in zero through four runs",
        [sum(r[2] == i for r in result) for i in range(5)],
    )
    print("Always missed", [r[3] for r in result if not r[2]])
    for row in result[:10]:
        print(*row)

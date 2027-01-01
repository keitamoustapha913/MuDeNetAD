"""Verify direct chip inference and separate missing defects from outline errors."""

from itertools import pairwise

from context_absence_audit import summary
from context_chip_audit import merge
from context_chip_review_audit import audit as validate
from context_complete_cells_errors import compare
from moving_evidence_audit import load
from normal_parts.live_evaluate import report

PAIRS = ((42, 7), (7, 42), (13, 29), (29, 13))
OFFSETS = (0, -1, 1, -2, 2)


def checked(rows, prior, alerts):
    expected = merge(prior, alerts, "direction")
    if rows.keys() != expected.keys():
        raise ValueError("Different photographs")
    result = {}
    for k, (route, variants) in rows.items():
        previous = prior[k][0]
        selected = (
            "chip" if previous in ("clear", "direction") and k in alerts else previous
        )
        if route != selected or len(variants) != 5 or variants[0] != expected[k]:
            raise ValueError(f"Unexpected direct decision for {k}")
        areas = []
        for i in (3, 1, 0, 2, 4):
            n, h, p = variants[i]
            if n != expected[k][0] or not 0 <= h <= min(n, p):
                raise ValueError("Invalid mask counts")
            areas.append((h, p - h))
        if any(c < a or d < b for (a, b), (c, d) in pairwise(areas)):
            raise ValueError("Inconsistent nested boundaries")
        result[k] = [route, variants[0]]
    return result


def error_budget(rows):
    spent = {}
    for k, (route, (n, h, p)) in rows.items():
        if not k.startswith("structural_anomalies/"):
            continue
        entry = spent.setdefault(route, [0, 0, 0, 0])
        entry[0] += 1
        entry[1] += int(h > 0)
        entry[2] += p - h
        entry[3] += n - h
    return spent


def boundary_scores(rows, route=None):
    for i, offset in enumerate(OFFSETS):
        counts = {
            k: v[i if route is None or r == route else 0] for k, (r, v) in rows.items()
        }
        result = report({"pushpins": counts})["all"]
        yield offset, *(round(item["pooled"], 3) for item in result.values())


def rescue_ceiling(rows):
    """Replace every totally missed defect with a perfect mask for diagnosis only."""
    counterfactual = {}
    for k, (_, counts) in rows.items():
        n, h, _ = counts
        counterfactual[k] = (
            [n, n, n] if k.startswith("structural_anomalies/") and not h else counts
        )
    return report({"pushpins": counterfactual})["all"]["structural_anomalies"]["pooled"]


def audit():
    list(validate())
    runs = []
    for seed, confirmation in PAIRS:
        [data] = load(f"context_chip_live_{seed}.txt")
        [original] = load(f"context_complete_cells_{seed}.txt")
        [chips] = load(f"context_chip_review_{seed}.txt")
        if (
            data[:3] != ["pushpins", seed, confirmation]
            or data[:3] != original[:3]
            or chips[:2] != data[:2]
        ):
            raise ValueError("Different configuration")
        rows = checked(data[-1], original[-1], chips[-1][-1])
        runs.append(rows)
        counts = {k: v for k, (_, v) in rows.items()}
        physical = report({"pushpins": counts})["all"]["structural_anomalies"]
        yield seed, "scores", len(rows), *summary({"pushpins": counts})
        yield (
            seed,
            "pixels",
            physical["actual_pixels"],
            physical["correct_pixels"],
            physical["predicted_pixels"],
        )
        yield seed, "errors", error_budget(rows)
        yield seed, "perfect_miss_recovery", round(rescue_ceiling(rows), 3)
        for route in sorted(error_budget(rows)):
            if route != "clear":
                yield seed, route, [r[2] for r in boundary_scores(data[-1], route)]
        yield seed, "boundaries", list(boundary_scores(data[-1]))
    errors = compare(runs)
    yield "reached", [sum(row[2] == i for row in errors) for i in range(len(runs) + 1)]
    yield "persistent", [row[3] for row in errors if not row[2]]


if __name__ == "__main__":
    for row in audit():
        print(*row)

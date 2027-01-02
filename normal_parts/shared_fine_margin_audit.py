"""Recount all Dice rows from raw pixel totals and bound a frozen photo alarm."""

from pathlib import Path


def ceiling(actual, silent):
    reachable = actual - silent
    return 200 * reachable / max(1, actual + reachable)


def summarize(rows):
    groups = {}
    for line in rows:
        product, seed, method, *fields = line.split()
        group = groups.setdefault((product, seed, method), {})
        if fields[0].endswith("_anomalies"):
            group[fields[0]] = tuple(map(int, fields[1:6]))
        else:
            group["dice"] = [fields[i] for i in (0, 2, 4)]
    for (product, seed, method), group in groups.items():
        a, b = [group[k + "_anomalies"] for k in ("logical", "structural")]
        if a[3] != b[3]:
            raise ValueError("Healthy pixel counts differ")
        # Count false positives on healthy photos just once for combined Dice.
        both = tuple(x + y if i != 3 else x for i, (x, y) in enumerate(zip(a, b)))
        for kind, counts, expected in zip(
            ("logical", "structural", "combined"), (a, b, both), group["dice"]
        ):
            actual, correct, wrong, healthy, silent = counts
            missed = actual - correct - silent
            if min(*counts, missed) < 0:
                raise ValueError("Inconsistent alarm or overlap counts")
            dice = 200 * correct / max(1, actual + correct + wrong + healthy)
            if f"{dice:.3f}" != expected:
                raise ValueError(
                    f"Pixel recount disagrees for {product} {seed} {method} {kind}"
                )
            if method == "joint_prior":
                yield f"{product} {seed} {kind} {wrong + healthy} {missed} {silent} {100 * silent / max(1, actual):.3f} {ceiling(actual, silent):.3f}"


if __name__ == "__main__":
    print(
        *summarize(Path("shared_fine_margin_results.txt").read_text().splitlines()),
        sep="\n",
    )

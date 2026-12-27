"""Audit the standalone detector from per-photo intersection and area counts."""

from collections import Counter

SPLITS = ("good", "logical_anomalies", "structural_anomalies")
COUNTS = {
    "breakfast_box": (102, 83, 90),
    "splicing_connectors": (119, 108, 85),
    "pushpins": (138, 91, 81),
    "screw_bag": (122, 137, 82),
    "juice_bottle": (94, 142, 94),
}


def metrics(rows, threshold):
    truth = pred = hit = misses = alarms = 0
    photos = []
    for group, (t, h, p) in rows:
        if (
            group not in SPLITS
            or min(t, h, p) < 0
            or h > min(t, p)
            or (group == "good") != (t == 0)
        ):
            raise ValueError("Inconsistent pixel counts")
        truth += t
        pred += p
        hit += h
        if t:
            photos.append(200 * h / (t + p))
            misses += h == 0
        else:
            alarms += p > 0
    if not photos:
        raise ValueError("No defective images")
    return (
        200 * hit / (truth + pred),
        sum(photos) / len(photos),
        misses,
        alarms,
        200 * hit > threshold * (truth + pred),
    )


def audit(data):
    if data.keys() != COUNTS.keys():
        raise ValueError("Incomplete benchmark")
    for n, counts in COUNTS.items():
        seen = Counter(k.split("/")[0] for k in data[n])
        if seen != dict(zip(SPLITS, counts, strict=True)):
            raise ValueError(f"Unexpected splits for {n}")
    for name in (*COUNTS, "all"):
        rows = [
            (k.split("/")[0], v)
            for n, d in data.items()
            if name in (n, "all")
            for k, v in d.items()
        ]
        for group, target in zip((*SPLITS[1:], "combined"), (80, 85, 80), strict=True):
            selected = [
                (g, v) for g, v in rows if g in ("good", group) or group == "combined"
            ]
            yield name, group, metrics(selected, target)


if __name__ == "__main__":
    from .contour_transfer_results import current

    for seed in ("42", "7"):
        rows = current(seed)
        passed = 0
        logical_means = []
        for n, g, (score, mean, misses, alarms, ok) in audit(rows):
            print(
                seed,
                n,
                g,
                f"pooled {score:.2f}% mean {mean:.2f}%",
                misses,
                "misses",
                alarms,
                "false alarms",
            )
            passed += n != "all" and ok
            if n != "all" and g == "logical_anomalies":
                logical_means.append(mean)
        print(seed, passed, "of 15 pooled targets")
        print(
            seed,
            sum(x > 80 for x in logical_means),
            "of",
            len(logical_means),
            "products above 80% mean logical Dice",
            f"(minimum {min(logical_means):.4f}%)",
        )

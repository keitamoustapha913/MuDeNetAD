"""Separate missed defects, incomplete outlines and excessive predictions."""

from collections import Counter

from .shared_recolor_report import selected


def breakdown(rows):
    missing = incomplete = excess = 0
    for name, (area, hit, predicted) in rows.items():
        if not name.startswith("structural_anomalies/"):
            continue
        if hit:
            incomplete += area - hit
        else:
            missing += area
        excess += predicted - hit
    return missing, incomplete, excess


def repeated(rows, minimum=5):
    """Report recurring areas across splits. Area alone cannot establish equal masks."""
    frequencies = Counter(predicted for _, _, predicted in rows.values() if predicted)
    for area, count in frequencies.most_common():
        if count < minimum:
            break
        groups = Counter()
        for name, (_, hit, predicted) in rows.items():
            if predicted == area:
                group = name.split("/")[0]
                groups[group] += 1
                groups[group + "_excess"] += predicted - hit
        yield area, dict(groups)


if __name__ == "__main__":
    for seed in (42, 7):
        for product, rows in selected(seed).items():
            print(seed, product, breakdown(rows))
            for area, groups in repeated(rows):
                print("  ", area, groups)

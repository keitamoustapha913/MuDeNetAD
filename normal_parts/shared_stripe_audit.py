"""Recount pooled targets and measure sensitivity to removing one photograph."""

from .shared_stripe_report import selected


def audit(rows, group, target):
    active = [
        (n, h, a)
        for k, (n, h, a) in rows.items()
        if not n or group == "combined" or k.split("/")[0] == group
    ]
    actual, correct, predicted = map(sum, zip(*active, strict=True))
    total = actual + predicted
    if not total or any(n + a >= total for n, h, a in active):
        raise ValueError("Need at least two contributing photos")
    failures = sum(
        200 * (correct - h) <= target * (total - n - a) for n, h, a in active
    )
    return 200 * correct / total, failures, 200 * correct > target * total


if __name__ == "__main__":
    for seed in (42, 7):
        products = selected(seed)
        if len(products) != 5 or sum(map(len, products.values())) != 1568:
            raise ValueError("Missing test results")
        for product, rows in products.items():
            for group, target in [
                ("logical_anomalies", 80),
                ("structural_anomalies", 85),
                ("combined", 80),
            ]:
                value, failures, passed = audit(rows, group, target)
                print(seed, product, group, round(value, 4), failures)
                if not passed:
                    raise ValueError("Missed target")

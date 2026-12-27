"""Audit conditional second-region corrections against unrefined context masks."""

from .cohort_outline_check import OUTPUT, THRESHOLDS, selected
from .cohort_results import ARCHIVE, baseline, before, read
from .cohort_results import replay as check
from .five_product_audit import audit
from .flank_results import validate


def replay(rows, data, records, choice=4):
    # Validate every upstream score, including candidates that don't pass the correction.
    check(rows, data)
    if selected(rows, data) != {(n, k) for n, d in records.items() for k in d}:
        raise ValueError("Different selected photos")
    out = {n: d.copy() for n, d in rows.items()}
    for n, d in records.items():
        for k, options in d.items():
            truth, _, counts = data[n]["images"][k]
            if len(options) != 1 + len(THRESHOLDS) or options[0] != counts:
                raise ValueError("Different outline comparison")
            for pair in options:
                if len(pair) != 2:
                    raise ValueError("Invalid counts")
                validate([truth, *pair], truth)
            if options[choice][1]:
                out[n][k] = [truth, *options[choice]]
    return out


def current(seed):
    rows = baseline(seed, before(seed))
    return replay(rows, read(ARCHIVE)[seed]["second"], read(OUTPUT)[seed])


if __name__ == "__main__":
    for seed in ("42", "7"):
        base = baseline(seed, before(seed))
        data = read(ARCHIVE)[seed]["second"]
        for margin in (1, 1.25, 1.5, 2):
            for ratio in (1, 2, 4, 6):
                pending = selected(base, data, margin, ratio)
                print(seed, margin, ratio, len(pending), sorted(pending)[:5])
        for j, method in enumerate(("original", *THRESHOLDS)):
            rows = replay(base, data, read(OUTPUT)[seed], j)
            for n, g, result in audit(rows):
                if n in ("breakfast_box", "all") and g == "structural_anomalies":
                    print(seed, method, n, result)

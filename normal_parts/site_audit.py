"""Cross-check archived counts against original annotations and measure sensitivity."""

import sys
from pathlib import Path

import cv2 as cv

from localization_metrics import load_mask

from .data import read
from .five_product_audit import COUNTS, audit
from .site_wear_results import runs


def observations(root):
    out = {}
    for path in sorted(root.glob("test/*/*.png")):
        group = path.parent.name
        shape = read(path).shape[:2]
        size = 0 if group == "good" else int(load_mask(root, group, path, shape).sum())
        out[group + "/" + path.stem] = (size, shape[0] * shape[1])
    return out


def verify(records, annotations):
    if records.keys() != annotations.keys():
        raise ValueError("Different photo sets")
    for k, (truth, hit, pred) in records.items():
        area, pixels = annotations[k]
        if (
            area != truth
            or not 0 <= hit <= min(truth, pred)
            or truth + pred - hit > pixels
            or any(type(v) is not int for v in (truth, hit, pred))
        ):
            raise ValueError(f"Inconsistent pixel counts for {k}")


def sensitivity(rows, group, threshold):
    selected = [
        (t + p, h)
        for k, (t, h, p) in rows.items()
        if not t or group == "combined" or k.split("/")[0] == group
    ]
    total = sum(v for v, _ in selected)
    hits = sum(h for _, h in selected)
    if not total or any(v == total for v, _ in selected):
        raise ValueError("Need at least two contributing photos")
    scores = [200 * (hits - h) / (total - v) for v, h in selected]
    return 200 * hits / total, min(scores), sum(x <= threshold for x in scores)


def check(data, roots):
    if {r.name for r in roots} != COUNTS.keys() or len(roots) != len(COUNTS):
        raise ValueError("Supply all five distinct collection roots")
    for root in roots:
        ann = observations(root)
        for seed, (d, _) in data.items():
            verify(d[root.name], ann)
        print(root.name, len(ann), "photos verified", flush=True)
    for seed, (d, _) in data.items():
        passed = robust = 0
        for n, g, (score, m, miss, alarms, ok) in audit(d):
            if n == "all":
                continue
            t = 85 if g == "structural_anomalies" else 80
            value, minimum, failures = sensitivity(d[n], g, t)
            if value != score or (value > t) != ok:
                raise ValueError("Different pooled results")
            passed += ok
            robust += failures == 0
            print(
                seed,
                n,
                g,
                f"{score:.4f} mean {m:.4f} misses {miss} alarms {alarms} minimum {minimum:.4f} failing omissions {failures}",
            )
        print(seed, passed, "of 15 pooled,", robust, "with every single omission")


if __name__ == "__main__":
    cv.setNumThreads(1)
    check(runs(), [Path(p) for p in sys.argv[1:]])

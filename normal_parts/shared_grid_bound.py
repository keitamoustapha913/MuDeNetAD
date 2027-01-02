"""Evaluation-only upper bound for masks made from whole grid cells."""

import numpy as np


def ceiling(hit, area):
    # At the best ratio D, adding a cell helps iff its occupancy exceeds D/2.
    # An optimum is therefore a prefix of the occupancy ordering.
    h = hit.ravel()
    a = area.ravel()
    if not h.sum():
        return 0.0
    keep = h > 0
    h, a = h[keep], a[keep]
    order = np.argsort(-(h / a))
    return float((200 * h[order].cumsum() / (h.sum() + a[order].cumsum())).max())


def bounds(name, hit, area, labels):
    for group in ("logical_anomalies", "structural_anomalies", "combined"):
        selected = labels != "good" if group == "combined" else labels == group
        h, a = hit[selected], area[selected]
        individual = np.array([ceiling(x, y) for x, y in zip(h, a)])
        print(
            name,
            group,
            len(h),
            f"{ceiling(h, a):.3f}",
            f"{individual.mean():.3f}",
            int((individual < 50).sum()),
        )


if __name__ == "__main__":
    import sys
    from pathlib import Path

    import cv2 as cv

    from localization_metrics import load_mask

    from .data import read
    from .shared_witness_audit import counts

    cv.setNumThreads(1)
    for root in map(Path, sys.argv[1:]):
        items = {side: [] for side in (24, 48, 96, 192)}
        for path in sorted(root.glob("test/*/*.png")):
            label = path.parent.name
            if label != "good":
                truth = load_mask(root, label, path, read(path).shape[:2])
                for side, rows in items.items():
                    h, a = counts(truth.astype(bool), side)
                    rows.append((h.astype(np.int32), a.astype(np.int32), label))
        for side, rows in items.items():
            bounds(f"{root.name} {side}", *map(np.stack, zip(*rows)))

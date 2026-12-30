"""Check both sides of shortened shafts for evidence of an adjacent attachment."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .logical_scan_check import count
from .mobile_counts import GROUPS
from .mobile_ends import code, ends, locate, masks, strips, train_ends
from .mobile_surround import accessible


def clearance(row, ratio, *, both=True):
    _, _, w, z, left = row
    body = ratio[2]
    length = ratio[0] * body
    half = round(body * 0.6)
    middle = len(z) // 2
    lane = z[middle - half : middle + half + 1]
    gap = round(body / 5)
    span = round(length) + 1
    right = left + w + 1
    if left < gap + span or right + gap + span > z.shape[1]:
        return np.inf
    aggregate = max if both else min
    return aggregate(
        float(np.percentile(v, 90))
        for v in (
            lane[:, left - gap - span : left - gap],
            lane[:, right + gap : right + gap + span],
        )
    )


def project(row, logits, missing, ratio, roi):
    a, u, w, _, _ = row
    points = [a, a + w * u]

    def mask(j, r):
        return masks(roi.shape, (0, points, u, j), r)[0]

    # Project the learned aspect ratio over the unobserved length.
    scaled = ratio.copy()
    scaled[2] = missing / ratio[0]
    options = [mask(j, scaled) for j in (0, 1)]
    feasible = [j for j, m in enumerate(options) if m.any() and roi[m].all()]
    if not feasible:
        return None
    selected = max(feasible, key=lambda j: logits[j])
    return options[int(logits.argmax())], mask(selected, ratio), options[selected]


@torch.no_grad()
def inspect(rows, net, modes, ratio, level, roi):
    length = ratio[0] * ratio[2]
    best = 0, None
    for row in rows:
        w = row[2]
        deficits = [
            2 * m - w for m in modes if 0.55 * length < 2 * m - w < 1.8 * length
        ]
        if (
            not deficits
            or min(abs(w - 2 * m) for m in modes) < 0.45 * length
            or clearance(row, ratio) >= level
        ):
            continue
        scores = net(torch.tensor(code(ends(row)))).numpy().ravel()
        strength = float(-scores.max())
        if strength <= best[0]:
            continue
        deficit = min(deficits, key=lambda d: abs(d - length))
        proposals = project(row, scores, deficit, ratio, roi)
        if proposals is not None:
            best = strength, proposals
    return best


def paired(rows, net, modes, ratio, level, roi):
    eligible = [row for row in rows if clearance(row, ratio, both=False) < level]
    match = locate(eligible, net, modes, ratio)
    if match is None:
        return 0, None
    score, (a, b), direction, which = match
    w = np.linalg.norm(b - a)
    length = ratio[0] * ratio[2]
    missing = min((2 * m - w for m in modes), key=lambda d: abs(d - length))
    if missing <= length:
        return 0, None
    proposals = project(
        (a, direction, w, None, None), np.eye(2)[which], missing, ratio, roi
    )
    return (score, proposals) if proposals is not None else (0, None)


def collect(root):
    fit = train_ends(root)
    if fit is None:
        return None
    level, modes, ratio, load, margin, nets = fit
    records = {
        s: {"limit": 0.0, "images": {}, "paired": {"limit": 0.0, "images": {}}}
        for s in nets
    }
    for group in ("val", *GROUPS):
        folder = root / ("validation/good" if group == "val" else "test/" + group)
        for path in sorted(folder.glob("*.png")):
            im = load(path)
            rows = list(strips(im, margin))
            roi = accessible(im, margin).astype(bool)
            for s, net in nets.items():
                for method, record in (
                    (inspect, records[s]),
                    (paired, records[s]["paired"]),
                ):
                    score, proposals = method(rows, net, modes, ratio, level, roi)
                    if group == "val":
                        record["limit"] = max(record["limit"], score)
                    elif score > record["limit"]:
                        truth = (
                            np.zeros_like(im, bool)
                            if group == "good"
                            else load_mask(root, group, path, im.shape)
                        )
                        record["images"][group + "/" + path.stem] = [
                            score,
                            int(truth.sum()),
                            [count(m, truth)[1:] for m in proposals],
                        ]
    return records


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    args = parser.parse_args()
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    print(json.dumps({p.name: collect(p) for p in args.roots}, allow_nan=False))

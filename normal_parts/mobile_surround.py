"""Find unexplained material after assigning a normal mobile inventory."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from . import mobile_counts as mobile
from . import mobile_spectrum as spectrum
from . import site_debris as debris
from .angular_damage import gradient, locate
from .logical_scan_check import count


def accessible(im, margin):
    box = spectrum.geometry(im)
    if box is not None:
        area = spectrum.enclosure(im.shape, box, margin)
        if area is not None:
            return area
    return np.zeros_like(im, bool)


def targets(im, parts, peaks, margin):
    m = np.zeros(im.shape, "B")
    for x, y, w, h, a in parts:
        cv.fillConvexPoly(
            m, np.int32(cv.boxPoints(((2 * x, 2 * y), (2 * w, 22), a))), 1
        )
    for x, y, _ in peaks:
        cv.circle(m, (round(2 * x), round(2 * y)), 22, 1, -1)
    return m, accessible(im, margin)


def color(im):
    return cv.cvtColor(im, cv.COLOR_GRAY2BGR)


def templates(train, pairs):
    y, x = np.mgrid[-16:17, -50:51].astype("f")
    bank = []
    for i, parts in pairs.items():
        samples = []
        for u, v, w, h, deg in parts:
            c, s = np.cos(np.deg2rad(deg)), np.sin(np.deg2rad(deg))
            a = cv.remap(
                train[i],
                (u + c * x - s * y).astype("f"),
                (v + s * x + c * y).astype("f"),
                cv.INTER_LINEAR,
            )
            if a[:, x[0] < 0].sum() > a[:, x[0] > 0].sum():
                a = a[:, ::-1]
            samples.append(a)
        bank.append(samples)
    return [
        cv.resize(m, (51, 17), interpolation=cv.INTER_AREA)
        for m in np.median(bank, axis=0).astype("B")
    ]


def match(im, ts, level, peaks, margin, lengths):
    im = im.copy()
    im[~accessible(im, margin)] = 0
    for u, v, _ in peaks:
        cv.circle(im, (round(2 * u), round(2 * v)), 21, 0, -1)
    # Smooth reflections can resemble a part in normalized correlation.
    texture = cv.resize(
        np.float32(cv.absdiff(im, cv.blur(im, (7, 7)))),
        None,
        fx=0.25,
        fy=0.25,
        interpolation=cv.INTER_AREA,
    )
    im = cv.subtract(im, level - 20)
    ts = [cv.subtract(t, level - 20) for t in ts]
    g = cv.resize(im, None, fx=0.25, fy=0.25, interpolation=cv.INTER_AREA)
    center = (g.shape[1] / 2, g.shape[0] / 2)
    options = [[], []]
    for a in range(0, 180, 5):
        mat = cv.getRotationMatrix2D(center, a, 1)
        back = cv.invertAffineTransform(mat)
        img = cv.warpAffine(g, mat, g.shape[::-1])
        detail = cv.warpAffine(texture, mat, g.shape[::-1])
        for j, t in enumerate(ts):
            # Score the central 95% of the learned length at quarter scale.
            span = max(1, int(lengths[j] * 0.48))
            confidence = cv.blur(np.float32(img), (span, 4))[8:-8, 25:-25]
            roughness = cv.blur(detail, (span, 4))[8:-8, 25:-25]
            weight = np.minimum(1, confidence / 70) * np.minimum(1, roughness / 15)
            for k, b in enumerate((t, t[:, ::-1])):
                scores = cv.matchTemplate(img, b, cv.TM_CCOEFF_NORMED)
                scores *= weight
                for _ in range(2):
                    _, score, _, (x, y) = cv.minMaxLoc(scores)
                    p = back @ [x + 25, y + 8, 1]
                    angle = a + 180 * k
                    d = np.array([np.cos(np.deg2rad(angle)), np.sin(np.deg2rad(angle))])
                    options[j].append((score, p * 4 + 1.5, d))
                    cv.circle(scores, (x, y), 10, -2, -1)
    groups = [sorted(o, key=lambda v: -v[0])[:32] for o in options]

    def distinct(r, z):
        return np.linalg.norm(r[1] - z[1]) > 42 and (
            abs(r[2] @ z[2]) < 0.85
            or abs((r[1] - z[1]) @ [-r[2][1], r[2][0]]) > 19
            or np.linalg.norm(r[1] - z[1]) > 115
        )

    return max(
        ((r, z) for r in groups[0] for z in groups[1] if distinct(r, z)),
        key=lambda pair: sum(v[0] for v in pair),
        default=[o[0] for o in groups],
    )


def occupied(im, parts, lengths, r=18):
    m = np.zeros(im.shape, "B")
    for (score, p, d), w in zip(parts, lengths, strict=True):
        if score < 0.18:
            continue
        cv.line(
            m,
            tuple(np.int32(p - d * (w - 5))),
            tuple(np.int32(p + d * (w - 5))),
            1,
            r * 2,
        )
        cv.circle(m, tuple(np.int32(p + d * (w - 15))), 24, 1, -1)
    return m


def propose(im, peaks, parts, prob, lengths, margin, threshold=0.5):
    # A missing match leaves an ordinary part in the residual.
    if min(part[0] for part in parts) < 0.5:
        return 0, np.zeros(im.shape, bool)
    m = occupied(im, parts, lengths)
    for x, y, _ in peaks:
        cv.circle(m, (round(2 * x), round(2 * y)), 28, 1, -1)
    roi = cv.erode(accessible(im, margin).astype("B"), np.ones((31, 31), "B"))
    bit = np.uint8((m == 0) & (roi > 0) & (prob > threshold))
    closed = cv.morphologyEx(bit, cv.MORPH_CLOSE, np.ones((13, 13), "B"))
    n, labels, st, _ = cv.connectedComponentsWithStats(closed)
    k = st[1:, 4].argmax() + 1 if n > 1 else -1
    return int((labels == k).sum()), labels == k


def fit_geometry(root, *, radius_scale=4):
    paths = sorted(root.glob("train/good/*.png"))

    def read(p):
        return cv.cvtColor(mobile.read(p), cv.COLOR_BGR2GRAY)

    return geometry(paths, mobile.gray, read, radius_scale=radius_scale)


def geometry(paths, gray, read, *, radius_scale=4):
    sample = np.stack([gray(p) for p in paths[:64]])
    spec = mobile.discover(sample)
    if spec[0] < 0.6 or spec[1] != 1:
        return None
    train = np.stack([gray(p) for p in paths])
    found = spectrum.discover(train, spec)
    if found is None:
        return None
    level, lengths, pairs = found

    raw = [read(p) for p in paths]
    margin = spectrum.margins(train, raw, spec, radius_scale=radius_scale)
    if margin is None:
        return None
    scale = 6 / spec[3]

    def normalized(im):
        return cv.resize(im, None, fx=scale, fy=scale)

    crops = np.stack(
        [
            cv.getRectSubPix(normalized(im), (29, 29), tuple(map(float, xy * scale)))
            for im in train
            for xy in mobile.candidates(im, spec)
        ]
    )
    refs = crops.mean(0).astype("f"), np.mean([gradient(im) for im in crops], 0)

    def locate_parts(im, extra=0):
        points = locate(normalized(im), refs, spec[4] + extra)
        points[:, :2] /= scale
        return points

    ts = templates(train, pairs)
    return level, lengths, pairs, margin, read, locate_parts, ts, train, raw


def fit_inventory(root, seeds, *, radius_scale=4):
    fit = fit_geometry(root, radius_scale=radius_scale)
    if fit is None:
        return None
    return train_inventory(fit, seeds)


def train_inventory(fit, seeds):
    level, lengths, pairs, margin, read, locate_parts, ts, train, raw = fit
    labels = [targets(raw[i], pairs[i], locate_parts(train[i]), margin) for i in pairs]
    images = [color(raw[i]) for i in pairs]
    nets = {s: debris.detailfit(images, labels, s) for s in seeds}
    return level, lengths, len(pairs), margin, read, locate_parts, ts, nets


def collect(root, seeds):
    fit = fit_inventory(root, seeds)
    if fit is None:
        return dict.fromkeys(seeds)
    level, lengths, examples, margin, read, locate_parts, ts, nets = fit
    results = {
        s: {"examples": examples, "lengths": lengths, "limit": 0, "images": {}}
        for s in seeds
    }
    for g in ("val", *mobile.GROUPS):
        folder = root / ("validation/good" if g == "val" else "test/" + g)
        for p in sorted(folder.glob("*.png")):
            im = read(p)
            peaks = locate_parts(mobile.gray(p))
            parts = match(im, ts, level, peaks, margin, lengths)
            for s, net in nets.items():
                record = results[s]
                prob = debris.detailprob(net, color(im))
                area, mask = propose(im, peaks, parts, prob, lengths, margin)
                if g == "val":
                    record["limit"] = max(record["limit"], area)
                elif area > record["limit"]:
                    truth = (
                        np.zeros_like(mask)
                        if g == "good"
                        else load_mask(root, g, p, mask.shape)
                    )
                    record["images"][g + "/" + p.stem] = count(mask, truth)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    args = parser.parse_args()
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    rows = {42: {}, 7: {}}
    for root in args.roots:
        for seed, record in collect(root, rows).items():
            rows[seed][root.name] = record
    print(json.dumps(rows, allow_nan=False))

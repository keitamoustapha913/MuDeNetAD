"""Learn the number, attachment and color of links between recurring supports."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch
from torch import nn

from localization_metrics import load_mask

from .area_landmarks import thumbnail
from .data import read
from .logical_scan_check import count
from .role_vacancy_check import GROUPS

METHODS = ("link", "size", "attachment", "combined")


def pair(im):
    b, g, r = cv.split(im)
    v = np.maximum.reduce([r, g, b]) - np.minimum.reduce([r, g, b])
    m = cv.morphologyEx(
        (v > 0.34).astype("uint8"),
        cv.MORPH_OPEN,
        np.ones((4, 4), "uint8"),
        anchor=(1, 1),
    )
    _, _, stats, _ = cv.connectedComponentsWithStats(m)
    a = stats[1:]
    a = a[a[:, 4] > 0.008 * m.size]
    if len(a) != 2:
        return None
    a = a[a[:, 0].argsort()]
    x, _, w, _, _ = a.T
    if x[1] - x[0] - w[0] < im.shape[1] * 0.2:
        return None
    return a


def orientation(train):
    rates = [
        np.mean([pair(np.rot90(im, k)) is not None for im in train]) for k in range(2)
    ]
    k = int(np.argmax(rates))
    return (k, float(rates[k])) if rates[k] >= 0.95 else None


def support_bounds(im, small):
    p = pair(small)
    if p is None:
        return None
    v = np.ptp(im, axis=2)
    ends = []
    for j, (x, _, b, _, _) in enumerate(p):
        xx = round((x + 1 + b / 2) * im.shape[1] / small.shape[1])
        start = max(0, xx - 17)
        roi = v[:, start : xx + 17]
        mask = cv.morphologyEx(
            (roi > 119).astype("uint8"), cv.MORPH_OPEN, np.ones((9, 9), "uint8")
        )
        iy, ix = np.where(mask)
        if not len(iy):
            return None
        ends.append(
            [
                np.percentile(ix + start, 98 if j == 0 else 2),
                np.percentile(iy, 1),
                np.percentile(iy, 99),
            ]
        )
    ends = np.array(ends)
    x0, x1 = ends[:, 0].round().astype(int)
    if x1 - x0 < 32:
        return None
    return ends


def measure(im, small):
    ends = support_bounds(im, small)
    if ends is None:
        return None
    x0, x1 = ends[:, 0].round().astype(int)
    v = np.ptp(im, axis=2)
    bright = cv.morphologyEx(
        (im.min(2) > 220).astype("uint8"), cv.MORPH_OPEN, np.ones((1, 9), "uint8")
    )
    strip = ((v > 60) | (bright > 0))[:, x0 + 6 : x1 - 5]
    _, labels, stats, _ = cv.connectedComponentsWithStats(strip.astype("uint8"))
    tracks = []
    for i in np.where(stats[1:, 2] > 0.65 * strip.shape[1])[0] + 1:
        y, x = np.where(labels == i)
        pos = np.array([np.median(y[x < x.min() + 7]), np.median(y[x > x.max() - 7])])
        tracks.append((pos, np.median(im[y, x + x0 + 6], 0)))
    return ends, tracks, strip


def features(obs):
    ends, tracks, _ = obs
    pos, color = tracks[0]
    heights = ends[:, 2] - ends[:, 1]
    offsets = pos - ends[:, 1:].mean(1)
    return heights, offsets, color


@torch.random.fork_rng(devices=[])
def regress(inputs, targets, seed):
    torch.manual_seed(seed)
    x = torch.tensor(inputs, dtype=torch.float32)
    y = torch.tensor(targets, dtype=torch.float32)
    mu = x.mean(0)
    sd = x.std(0).clamp_min(1)
    center = y.mean()
    scale = y.std().clamp_min(1)
    net = nn.Sequential(
        nn.Linear(x.shape[1], 32),
        nn.SiLU(),
        nn.Linear(32, 32),
        nn.SiLU(),
        nn.Linear(32, 1),
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.01)
    for _ in range(350):
        loss = nn.functional.smooth_l1_loss(
            net((x - mu) / sd).flatten(), (y - center) / scale, beta=0.1
        )
        opt.zero_grad()
        loss.backward()
        opt.step()

    @torch.no_grad()
    def predict(a):
        return (
            net((torch.tensor(a, dtype=x.dtype) - mu) / sd).flatten() * scale + center
        ).numpy()

    return predict


def fit(train, val, seed):
    if any(o is None or len(o[1]) != 1 for o in train + val):
        return None
    h, d, c = map(np.stack, zip(*(features(o) for o in train)))
    # Predict support height from link appearance and the opposite attachment from one end.
    size = regress(c, h.mean(1), seed)
    partner = regress(np.stack([h, d], 2).reshape(-1, 2), d[:, ::-1].flatten(), seed)
    thickness = np.median([o[2].sum(0).mean() for o in train])

    def errors(obs):
        heights, offsets, color = features(obs)
        expected = float(size(color[None])[0])
        prediction = partner(np.column_stack([heights, offsets]))
        return expected, np.array(
            [abs(heights - expected).max(), abs(prediction - offsets[::-1]).mean()]
        )

    limits = np.max([errors(o)[1] for o in train + val], 0) + 1
    if limits[0] > 0.25 * h.mean() or limits[1] > 0.35 * h.mean():
        return None

    margin_floor = np.percentile(h / 2 - abs(d), 20)

    def infer(obs):
        if obs is None:
            return None
        ends, tracks, strip = obs
        x0, x1 = ends[:, 0].round().astype(int)
        pad = round(thickness * 0.65)
        mask = np.zeros((len(strip), 320), np.uint8)

        def band(upper, lower):
            points = np.array(
                [[x0, upper[0]], [x1, upper[1]], [x1, lower[1]], [x0, lower[0]]]
            )
            cv.fillConvexPoly(mask, np.rint(points).astype("int32"), 1)

        def link():
            m = mask[:, x0 + 6 : x1 - 5]
            m[:] = cv.morphologyEx(
                strip.astype("uint8"), cv.MORPH_OPEN, np.ones((1, 5), "uint8")
            )
            mask[:, x0 : x0 + 6] = m[:, :1]
            mask[:, x1 - 5 : x1 + 1] = m[:, -1:]
            cv.dilate(mask, np.ones((3, 3), "uint8"), dst=mask)

        if not tracks:
            if strip.any(0).mean() > 0.1:
                return None
            band(ends[:, 1] - pad, ends[:, 2] + pad)
            return 0, mask
        if len(tracks) > 1 or strip.sum(0).mean() > 1.75 * thickness:
            link()
            return 0, mask
        expected, err = errors(obs)
        heights, offsets, color = features(obs)
        if np.linalg.norm(c - color, axis=1).min() > 45:
            link()
            return 0, mask
        if err[0] > limits[0]:
            link()
            for j, (x, top, bottom) in enumerate(ends):
                target = (
                    heights[1 - j]
                    if abs(heights[0] - heights[1]) > limits[0]
                    else expected
                )
                change = target - heights[j]
                slope = (
                    offsets[j] - offsets[1 - j] if target != expected else offsets[j]
                )
                for sign, edge in [(-1, top), (1, bottom)]:
                    amount = np.clip(
                        abs(change) * 0.5
                        + sign * np.sign(change) * slope
                        + (
                            max(0, min(target, heights[j]) / 2 - margin_floor)
                            if target == expected
                            else 0
                        ),
                        0,
                        abs(change),
                    )
                    if amount < 1:
                        continue
                    cv.rectangle(
                        mask,
                        (round(x), round(edge)),
                        (
                            round(x + (2 * j - 1) * thickness * 10),
                            round(edge + sign * np.sign(change) * amount),
                        ),
                        1,
                        -1,
                    )
            return 1, mask
        if err[1] > limits[1]:
            center = ends[:, 1:].mean(1)
            margin = thickness * 2
            band(center + offsets.min() - margin, center + offsets.max() + margin)
            return 2, mask
        return None

    return infer, limits.tolist(), float(thickness)


def collect(root, seed, train=None, images=None):
    def paths(g):
        folder = root / {"train": "train/good", "val": "validation/good"}.get(
            g, "test/" + g
        )
        return sorted(folder.glob("*.png"))

    if train is None:
        train = np.stack([thumbnail(read(p)) for p in paths("train")])
    found = orientation(train)
    if found is None:
        return None
    turn, rate = found

    def observations(g):
        for i, path in enumerate(paths(g)):
            if images is None:
                raw = read(path)
                small = thumbnail(raw)
                rotated = np.rot90(raw, turn)
                im = cv.resize(
                    rotated,
                    (320, round(320 * rotated.shape[0] / rotated.shape[1])),
                    interpolation=cv.INTER_AREA,
                )
            else:
                im, small = images[g][i]
            yield path, measure(im, np.rot90(small, turn))

    model = fit(*[[o for _, o in observations(g)] for g in ("train", "val")], seed)
    if model is None:
        return None
    infer, limits, thickness = model
    records = {}
    for g in GROUPS:
        for path, obs in observations(g):
            result = infer(obs)
            if result is None:
                continue
            j, m = result
            shape = read(path).shape[:2]
            truth = (
                np.zeros(shape, bool)
                if g == "good"
                else load_mask(root, g, path, shape)
            )
            pred = (
                cv.resize(
                    np.rot90(m, -turn), shape[::-1], interpolation=cv.INTER_NEAREST
                )
                > 0
            )
            records[g + "/" + path.stem] = [j, *count(pred, truth)]
    return {
        "turn": turn,
        "rate": rate,
        "limits": limits,
        "thickness": thickness,
        "images": records,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seed", type=int)
    parser.add_argument("roots", nargs="+", type=Path)
    args = parser.parse_args()
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    print(
        json.dumps({p.name: collect(p, args.seed) for p in args.roots}, allow_nan=False)
    )

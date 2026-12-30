"""Learn paired texture positions and distinguish inner texture motion from whole-part motion."""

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
from .mobile_counts import gray
from .role_vacancy_check import GROUPS
from .variant_extent import discover

METHODS = ("observed", "repaired", "nested", "combined")


def highpass(im):
    x = im.astype("f")
    return x - cv.GaussianBlur(x, (0, 0), 3)


def align(images, center, size):
    x, y = center
    w, h = size
    loc = np.tile(center, (len(images), 1))
    for _ in range(5):
        t = np.mean(
            [
                im[v - h : v + h + 1, u - w : u + w + 1]
                for im, (u, v) in zip(images, loc)
            ],
            0,
        )
        rr = round(0.73 * w)
        scores = [
            cv.matchTemplate(
                im[y - h - rr : y + h + rr + 1, x - w - rr : x + w + rr + 1],
                t,
                cv.TM_CCOEFF_NORMED,
            )
            for im in images
        ]
        loc = np.array([cv.minMaxLoc(a)[3] for a in scores]) + np.array(center) - rr
        loc -= np.rint(loc.mean(0) - center).astype(int)
        loc = np.clip(loc, [w, h], np.array(images.shape[:0:-1]) - [w + 1, h + 1])
    return t


def peak(im, t):
    a = cv.matchTemplate(im, t, cv.TM_CCOEFF_NORMED)
    _, v, _, (x, y) = cv.minMaxLoc(a)
    return (x + t.shape[1] // 2, y + t.shape[0] // 2, v)


@torch.random.fork_rng(devices=[])
def denoiser(points, seed):
    torch.manual_seed(seed)
    x = torch.tensor(points[:, :, :2], dtype=torch.float32)
    mean = x.mean(0)
    sd = x.std(0).clamp_min(1.0)
    y = (x - mean) / sd
    net = nn.Sequential(
        nn.Flatten(),
        nn.Linear(4, 48),
        nn.SiLU(),
        nn.Linear(48, 48),
        nn.SiLU(),
        nn.Linear(48, 4),
        nn.Unflatten(1, (2, 2)),
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.004)
    for _ in range(600):
        ids = torch.randint(len(y), (128,))
        clean = y[ids]
        v = clean.clone()
        v[torch.arange(96), torch.randint(2, (96,))] += torch.randn(96, 2) * 5
        v[96:112] = (x[ids[96:112]].flip(1) - mean) / sd
        loss = nn.functional.smooth_l1_loss(net(v), clean)
        opt.zero_grad()
        loss.backward()
        opt.step()

    @torch.no_grad()
    def pred(obs):
        a = torch.tensor(obs[:, :, :2], dtype=torch.float32)
        estimate = net((a - mean) / sd).clamp(y.amin(0), y.amax(0)) * sd + mean
        return estimate.numpy(), ((a - estimate) / sd).norm(dim=2).numpy()

    return pred


def patches(images, points, r):
    return np.stack(
        [
            cv.getRectSubPix(im, (2 * r + 1, 2 * r + 1), tuple(p[:2].astype("f")))
            for im, p in zip(images, points, strict=True)
        ]
    )


def bounds(images, points, w, h):
    radius = 2 * w + 1
    x = patches(images, points, radius).astype("f")
    sides = []
    for axis, half in [(2, w), (1, h)]:
        gradient = np.abs(np.diff(x, axis=axis)).mean((0, 3 - axis))
        offsets = np.arange(round(0.8 * half), round(1.5 * half) + 1)
        for sign in (-1, 1):
            candidates = sign * offsets
            sides.append(int(candidates[gradient[radius + candidates].argmax()]))
    return sides


def fit(train, val, ids, layout, scale, seed):
    _, b, c, d, center, _, end = layout
    r = round((c - b) * scale * 0.41)
    centers = [
        (round(center * scale), round(z * scale / 2)) for z in (b + c, d + end - 2)
    ]
    if r < 6 or any(
        min(x, train.shape[2] - 1 - x) < 2 * r
        or min(y, train.shape[1] - 1 - y) < h + round(0.73 * r)
        for (x, y), h in zip(centers, (r, r // 2))
    ):
        return None
    high = np.stack([highpass(im) for im in train])
    first = [align(high[ids == j], centers[0], (r, r)) for j in np.unique(ids)]
    second = align(high, centers[1], (r, r // 2))

    def scan(im, turns):
        matches = np.array(
            [peak(im, np.rot90(t, j)) for j in range(turns) for t in first]
        )
        i = matches[:, 2].argmax()
        return np.stack([matches[i], peak(im, second)]), i // len(first)

    points = np.stack([scan(im, 1)[0] for im in high])
    vh = [highpass(im) for im in val]
    check = np.stack([scan(im, 1)[0] for im in vh])
    normal = np.vstack([points, check])
    if np.any(normal[:, :, 2] < 0.3) or np.any(np.abs(normal[:, :, :2] - centers) > r):
        return None
    predict = denoiser(points, seed)
    limit = predict(normal)[1].max(0) * 1.25
    strength = points[:, :, 2].min(0)
    dx = normal[:, 0, 0] - normal[:, 1, 0]
    spread = max(1, np.abs(dx).max()) * 2
    margins = np.column_stack([np.full(2, dx.std()), normal[:, :, 1].std(0)]) * 2
    boxes = [bounds(train, points[:, j], r, h) for j, h in enumerate((r, r // 2))]
    # Suppress the central texture so the surrounding frame votes independently.
    outer, inner = round(1.6 * r), round(0.86 * r)
    frame = patches(high, points[:, 0], outer).mean(0)
    frame[outer - inner : outer + inner + 1, outer - inner : outer + inner + 1] = 0
    borders = np.array([peak(im, frame) for im in [*high, *vh]])
    distances = np.linalg.norm(borders[:, :2] - normal[:, 0, :2], axis=1)
    tolerance = 2 * max(
        1, np.percentile(distances[: len(train)], 99), distances[len(train) :].max()
    )
    reliable = np.median(borders[:, 2]) * 0.8

    def infer(raw):
        im = highpass(raw)
        pair, turn = scan(im, 4)
        estimate, err = predict(pair[None])
        border = peak(im, frame)
        distance = np.linalg.norm(pair[0, :2] - border[:2])
        observed = np.zeros_like(raw)
        repaired = observed.copy()
        nested = observed.copy()

        def rectangle(mask, j, xy, pad):
            x, y = xy
            a, b, c, d = boxes[j]
            left, top, right, bottom = np.rint(
                [x + a - pad[0], y + c - pad[1], x + b + pad[0], y + d + pad[1]]
            ).astype(int)
            cv.rectangle(mask, (left, top), (right, bottom), 1, -1)

        def disk(xy):
            cv.circle(
                nested, tuple(np.rint(xy[:2]).astype(int)), round(0.47 * r), 1, -1
            )

        confident = pair[:, 2] > 0.6 * strength
        if turn and confident[0]:
            if pair[0, 2] >= strength[0]:
                rectangle(nested, 0, pair[0, :2], (0, 0))
            else:
                disk(pair[0])
        elif border[2] > reliable:
            if not confident[0]:
                disk(border)
            elif tolerance < distance < 0.65 * r:
                disk(border)
                disk(pair[0])
        if confident.all() and not turn:
            shifted = err[0] > limit
            if not shifted.any() and abs(pair[0, 0] - pair[1, 0]) > spread:
                shifted[np.abs(pair[:, 0] - normal[:, :, 0].mean(0)).argmax()] = True
            for j in np.flatnonzero(shifted):
                rectangle(observed, j, pair[j, :2], (0, 0))
                rectangle(repaired, j, estimate[0, j], margins[j])
        repaired |= observed
        return observed, repaired, nested, nested if nested.any() else repaired

    return infer, boxes, limit.tolist()


def collect(root, seed, train=None, images=None):
    def paths(g):
        folder = root / {"train": "train/good", "val": "validation/good"}.get(
            g, "test/" + g
        )
        return sorted(folder.glob("*.png"))

    if train is None:
        train = np.stack([thumbnail(read(p)) for p in paths("train")])
    found = discover(train, seed)
    if found is None:
        return None
    score, ids, turns, layout, _ = found

    def batch(g):
        raw = images[g] if images is not None else np.stack([gray(p) for p in paths(g)])
        return np.ascontiguousarray(np.rot90(raw, turns, (1, 2)))

    raw = batch("train")
    model = fit(
        raw, batch("val"), ids, layout, raw.shape[1] / max(train.shape[1:3]), seed
    )
    if model is None:
        return None
    infer, boxes, limits = model
    records = {}
    for g in GROUPS:
        for path, im in zip(paths(g), batch(g), strict=True):
            opts = infer(im)
            if not opts[-1].any():
                continue
            shape = read(path).shape[:2]
            truth = (
                np.zeros(shape, bool)
                if g == "good"
                else load_mask(root, g, path, shape)
            )
            masks = [
                cv.resize(
                    np.uint8(np.rot90(m, -turns)),
                    shape[::-1],
                    interpolation=cv.INTER_NEAREST,
                )
                > 0
                for m in opts
            ]
            records[g + "/" + path.stem] = [
                int(truth.sum()),
                [list(count(m, truth)[1:]) for m in masks],
            ]
    return {
        "score": score,
        "counts": np.bincount(ids).tolist(),
        "turns": turns,
        "boxes": boxes,
        "limits": limits,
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

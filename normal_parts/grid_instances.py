"""Learn normal occupancy, repeated item appearance and partition continuity from a grid."""

import argparse
import itertools
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch
from scipy.signal import find_peaks
from torch import nn

from localization_metrics import load_mask

from .area_landmarks import thumbnail
from .data import read
from .logical_scan_check import count
from .role_vacancy_check import GROUPS

METHODS = ("color", "shape", "classified", "combined")


def lattice(mean, prominence, distance):
    v = mean.min(2)
    axes = [
        find_peaks(v.mean(i), prominence=prominence, distance=distance)[0]
        for i in [0, 1]
    ]
    if any(len(a) < 3 or np.std(np.diff(a)) > 0.15 * np.mean(np.diff(a)) for a in axes):
        return None
    return axes


def cuts(im, xy):
    v = im.min(2).astype("f")
    return [
        np.array([j + int(np.argmax(v.mean(i)[j - 4 : j + 5])) - 4 for j in a])
        for i, a in enumerate(xy)
    ]


def sections(im, xy):
    x, y = cuts(im, xy)
    cells = [
        (l, t, r, b) for t, b in itertools.pairwise(y) for l, r in itertools.pairwise(x)
    ]
    walls = []
    for j in x[1:-1]:
        for t, b in itertools.pairwise(y):
            walls.append((j - 2, t, j + 2, b))
    for j in y[1:-1]:
        for l, r in itertools.pairwise(x):
            walls.append((l, j - 2, r, j + 2))
    return cells, walls


def strength(v, wall):
    l, t, r, b = wall
    a = (
        v[t + 6 : b - 6, l - 2 : r + 3]
        if r - l == 4
        else v[t - 2 : b + 3, l + 6 : r - 6].T
    )
    return np.median(a.max(1))


def patch(im, cell):
    l, t, r, b = cell
    return cv.resize(im[t:b, l:r], (60, 56), interpolation=cv.INTER_LINEAR)


def align(im):
    pts = np.argwhere(np.ptp(im, 2) > 65)[:, ::-1].astype("f")
    center = pts.mean(0)
    d = cv.PCACompute(pts, mean=None)[1][0]
    rot = cv.getRotationMatrix2D(
        tuple(center), np.degrees(np.arctan2(d[1], d[0])).item(), 1
    )
    rot[:, 2] += np.array([28, 28]) - center
    a = cv.warpAffine(im, rot, (57, 57), borderValue=(30, 30, 30))
    if a[27:30, 40:54].mean() < a[27:30, 3:17].mean():
        a = a[:, ::-1]
    return a


def templates(t):
    out = []
    for a in range(0, 360, 10):
        rot = cv.getRotationMatrix2D((28, 28), a, 1)
        im = cv.warpAffine(t, rot, (57, 57), borderValue=(30, 30, 30))
        fg = im.max(2) > 54
        body = np.ptp(im, 2) > 65
        out.append([np.ptp(im, 2)[15:42, 15:42].astype("f"), fg, body])
    return out


@torch.random.fork_rng(devices=[])
def classifier(bank, seed):
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    x = bank[:, 15:42, 15:42].copy()
    neg = x.copy()
    for i, crop in enumerate(neg):
        if i % 2 == 0:
            color = np.median(crop[np.ptp(crop, 2) > 65], 0)
            crop[:] = 30
            w, h = rng.integers(8, 13), rng.integers(3, 7)
            crop[13 - h : 14 + h, 13 - w : 14 + w] = color
            crop[:] = cv.GaussianBlur(crop, (3, 3), 0.65)
        else:
            crop[:] = crop[:, :, rng.permutation(3)] * rng.uniform(0.4, 0.8)
    net = nn.Sequential(
        nn.AvgPool2d(3), nn.Flatten(), nn.Linear(243, 32), nn.SiLU(), nn.Linear(32, 1)
    )
    imgs = (
        torch.tensor(
            np.concatenate([x, neg]).transpose(0, 3, 1, 2), dtype=torch.float32
        )
        / 255
    )
    labels = torch.arange(len(imgs)) < len(x)
    opt = torch.optim.AdamW(net.parameters(), lr=0.004)
    for _ in range(300):
        idx = torch.randint(len(imgs), (128,))
        shift = torch.randint(-1, 2, (2,)).tolist()
        batch = torch.roll(imgs[idx], shift, (2, 3))
        loss = nn.functional.binary_cross_entropy_with_logits(
            net(batch).flatten(), labels[idx].float()
        )
        opt.zero_grad()
        loss.backward()
        opt.step()

    @torch.no_grad()
    def pred(crops):
        return (
            net(torch.tensor(crops.transpose(0, 3, 1, 2), dtype=torch.float32) / 255)
            .flatten()
            .sigmoid()
            .numpy()
        )

    return pred


def stamp(t, x, y):
    return (
        cv.warpAffine(
            t.astype("uint8"), np.float32([[1, 0, x - 28], [0, 1, y - 28]]), (60, 56)
        )
        > 0
    )


def search(im, temps):
    z = np.ptp(im, 2).astype("f")
    crops = []
    masks = []
    scores = []
    for _ in range(3):
        v = cv.copyMakeBorder(z, 13, 13, 13, 13, cv.BORDER_CONSTANT)
        energy = cv.boxFilter(v * v, -1, (27, 27), normalize=False)[13:-13, 13:-13]
        candidates = []
        for j, (t, fg, body) in enumerate(temps):
            a = cv.matchTemplate(v, t, cv.TM_CCORR)
            a /= np.sqrt(np.sum(t**2) * np.maximum(2.0e6, energy))
            _, s, _, (x, y) = cv.minMaxLoc(a)
            b = stamp(body, x, y)
            f = stamp(fg, x, y)
            needle = f & ~cv.dilate(b.astype("uint8"), np.ones((3, 3), "uint8")).astype(
                bool
            )
            quality = np.mean(im[:, :, 2][needle] > 50) if needle.any() else 0
            candidates.append((s + 0.095 * quality, s, x, y, b, f, j))
        score, s, x, y, b, f, j = max(candidates, key=lambda x: x[0])
        rot = cv.getRotationMatrix2D((x, y), -10 * j, 1)
        rot[:, 2] += np.array([13 - x, 13 - y])
        crops.append(cv.warpAffine(im, rot, (27, 27), borderValue=(30, 30, 30)))
        masks.append(f)
        scores.append((s, x, y, score))
        z[cv.dilate(b.astype("uint8"), np.ones((3, 3), "uint8")) > 0] = 0
    return np.array(scores), np.stack(masks), np.stack(crops)


def fit(train, val, seed):
    xy = lattice(train.mean(0), 15, 20)
    if xy is None or any(
        a[0] < 8 or a[-1] >= length - 8 or np.diff(a).min() < 30
        for a, length in zip(xy, train.shape[1:3][::-1])
    ):
        return None
    masses = []
    levels = []
    bank = []
    for i, im in enumerate([*train, *val]):
        cells, walls = sections(im, xy)
        contrast = np.ptp(im, 2) > 65
        v = im.min(2)
        levels.extend(strength(v, wall) for wall in walls)
        for j, cell in enumerate(cells):
            l, t, r, b = cell
            masses.append(int(contrast[t:b, l:r].sum()))
            if i < len(train) and (i * len(cells) + j) % 6 == 0:
                crop = patch(im, cell)
                if (np.ptp(crop, 2) > 65).sum() < 10:
                    return None
                bank.append(align(crop))
    if min(masses) < 0.6 * np.median(masses) or max(masses) > 1.5 * np.median(masses):
        return None
    bank = np.stack(bank)
    temps = templates(np.median(bank, 0).astype("uint8"))
    predict = classifier(bank, seed)
    low, high, limit = min(masses) * 0.25, max(masses) * 1.05, float(min(levels) * 0.75)

    def infer(im):
        cells, walls = sections(im, xy)
        color = np.zeros(im.shape[:2], "uint8")
        shaped = color.copy()
        classified = color.copy()
        contrast = np.ptp(im, 2) > 65
        for cell in cells:
            l, t, r, b = cell
            region = np.s_[t:b, l:r]
            n = contrast[region].sum()
            if n < low:
                for m in (color, shaped, classified):
                    m[t + 1 : b - 1, l + 1 : r - 1] = 1
            elif n > high:
                color[region] = contrast[region]
                crop = patch(im, cell)
                scores, masks, crops = search(crop, temps)
                active = scores[:, 0] > 0.55
                outline = masks[active].any(0)
                good = active & (predict(crops) > 0.9)
                selected = outline
                if good.sum() == 1:
                    residual = (np.ptp(crop, 2) > 45) & ~cv.dilate(
                        masks[good][0].astype("uint8"), np.ones((3, 3), "uint8")
                    ).astype(bool)
                    if residual.sum() > 30:
                        selected = residual
                for m, candidate in [(shaped, outline), (classified, selected)]:
                    m[region] = cv.resize(
                        candidate.astype("uint8"),
                        (r - l, b - t),
                        interpolation=cv.INTER_NEAREST,
                    )
        combined = classified.copy()
        v = im.min(2)
        for wall in walls:
            if strength(v, wall) < limit:
                l, t, r, b = wall
                combined[t:b, l:r] = 1
        return color, shaped, classified, combined

    return infer, {
        "axes": [a.tolist() for a in xy],
        "limits": [low, high, limit],
        "examples": len(bank),
    }


def collect(root, seed, train=None, images=None):
    def paths(g):
        folder = root / {"train": "train/good", "val": "validation/good"}.get(
            g, "test/" + g
        )
        return sorted(folder.glob("*.png"))

    if train is None:
        train = np.stack([thumbnail(read(p)) for p in paths("train")])
    if lattice(train.mean(0), 0.07, 5) is None:
        return None

    def load(g):
        if images is not None:
            return images[g]
        result = []
        for p in paths(g):
            im = read(p)
            result.append(
                cv.resize(
                    im,
                    None,
                    fx=320 / max(im.shape[:2]),
                    fy=320 / max(im.shape[:2]),
                    interpolation=cv.INTER_AREA,
                )
            )
        return np.stack(result)

    fitted = fit(load("train"), load("val"), seed)
    if fitted is None:
        return None
    infer, record = fitted
    records = {}
    for g in GROUPS:
        for path, im in zip(paths(g), load(g), strict=True):
            opts = infer(im)
            if not any(m.any() for m in opts):
                continue
            shape = read(path).shape[:2]
            truth = (
                np.zeros(shape, bool)
                if g == "good"
                else load_mask(root, g, path, shape)
            )
            records[g + "/" + path.stem] = [
                int(truth.sum()),
                [
                    count(
                        cv.resize(m, shape[::-1], interpolation=cv.INTER_NEAREST) > 0,
                        truth,
                    )[1:]
                    for m in opts
                ],
            ]
    record["images"] = records
    return record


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

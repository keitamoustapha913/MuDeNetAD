"""Learn grayscale component masks before testing color and position."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .logical_scan_check import count
from .paired_links import GROUPS, orientation, read, thumbnail

METHODS = ("rectangle", "appearance", "instances", "agreement")


def rectangles(im, cut):
    mask = cv.morphologyEx(
        np.uint8(im.max(2) > cut), cv.MORPH_OPEN, np.ones((11, 11), "B")
    )
    cnts = cv.findContours(mask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)[0]
    out = []
    for c in cnts:
        if cv.contourArea(c) < 0.01 * mask.size:
            continue
        out.append(cv.minAreaRect(c))
    return sorted(out, key=lambda box: box[0][0])


def boxes(im, cut):
    out = []
    for box in rectangles(im, cut):
        p = cv.boxPoints(box)
        a = np.zeros(im.shape[:2], "B")
        cv.fillConvexPoly(a, p.round().astype("i"), 1)
        (x, y), (w, h), ang = box
        poly = cv.boxPoints(((x * 2 + 0.5, y * 2 + 0.5), (w * 2, h * 2), ang))
        target = np.zeros(tuple(2 * v for v in im.shape[:2]), "B")
        cv.fillConvexPoly(target, poly.round().astype("i"), 1)
        out.append((x, a > 0, target > 0))
    return sorted(out, key=lambda item: item[0])


def inputs(images):
    return (
        torch.tensor(
            np.stack(
                [
                    cv.resize(
                        cv.cvtColor(im, cv.COLOR_BGR2GRAY),
                        (160, 80),
                        interpolation=cv.INTER_AREA,
                    )
                    for im in images
                ]
            )[:, None],
            dtype=torch.float32,
        )
        / 128
        - 1
    )


@torch.random.fork_rng(devices=[])
def fit(images, targets, seed):
    torch.manual_seed(seed)
    x = inputs(images)
    y = torch.tensor(
        np.stack(
            [
                cv.resize(m.astype("f"), (160, 80), interpolation=cv.INTER_AREA)
                for m in targets
            ]
        )[:, None]
    )
    nn = torch.nn
    net = nn.Sequential(
        nn.Conv2d(1, 8, 5, padding=2),
        nn.ReLU(),
        nn.Conv2d(8, 12, 5, padding=2),
        nn.ReLU(),
        nn.Conv2d(12, 8, 5, padding=2),
        nn.ReLU(),
        nn.Conv2d(8, 1, 1),
    )
    opt = torch.optim.Adam(net.parameters(), lr=0.004)
    for _ in range(160):
        ix = torch.randint(len(x), (8,))
        u = torch.randint(0, 47, (8,))
        v = torch.randint(0, 127, (8,))
        crops = torch.stack(
            [x[i, :, a : a + 32, b : b + 32] for i, a, b in zip(ix, u, v, strict=True)]
        )
        masks = torch.stack(
            [y[i, :, a : a + 32, b : b + 32] for i, a, b in zip(ix, u, v, strict=True)]
        )
        z = net(crops)
        loss = nn.functional.binary_cross_entropy_with_logits(z, masks)
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net


@torch.no_grad()
def predict(net, ims):
    return np.concatenate(
        [net(x)[:, 0].sigmoid().numpy() for x in inputs(ims).split(12)]
    )


def instances(prob):
    m = cv.resize(prob, (320, 160)) > 0.5
    _, l, stats, c = cv.connectedComponentsWithStats(m.astype("B"))
    out = []
    for k in range(1, len(c)):
        if stats[k, 4] < 0.01 * m.size:
            continue
        mask = l == k
        out.append((c[k, 0], mask, mask.repeat(2, 0).repeat(2, 1)))
    return sorted(out, key=lambda item: item[0])


def measure(im, parts):
    b, g, r = cv.split(im)
    v = np.maximum.reduce([b, g, r]) - np.minimum.reduce([b, g, r])
    return [(float(x), float(v[mask].mean()), target) for x, mask, target in parts]


def reference(rows):
    if not rows or any(len(row) != 2 for row in rows):
        return None
    centers = np.median([[x for x, _, _ in row] for row in rows], 0)
    limit = 0.9 * min(value for row in rows for _, value, _ in row)
    return [*centers.tolist(), limit]


def infer(row, ref):
    blank = np.zeros((320, 640), bool)
    if len(row) == 3:
        distances = [min(abs(x - a) for a in ref[:2]) for x, _, _ in row]
        return blank, row[int(np.argmax(distances))][2]
    if len(row) != 2:
        return blank, blank
    changed = [mask for _, value, mask in row if value < ref[2]]
    if len(changed) != 1:
        return blank, blank
    return changed[0], changed[0]


def fit_normal(normals, validation, seed):
    cut = float(np.percentile(normals.max(-1), 40))
    labels = [boxes(im, cut) for im in normals]
    if any(len(row) != 2 for row in labels):
        return None
    targets = [row[0][2] | row[1][2] for row in labels]
    net = fit(normals, targets, seed)

    def views(ims, labels):
        return [
            (measure(im, b), measure(im, instances(p)))
            for im, b, p in zip(ims, labels, predict(net, ims), strict=True)
        ]

    valid = validation
    calibration = views(normals, labels) + views(
        valid, [boxes(im, cut) for im in valid]
    )
    refs = [reference([r[j] for r in calibration]) for j in range(2)]
    if None in refs:
        return None
    return cut, refs, views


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

    def load(g):
        if images is not None:
            return images[g]
        return np.stack(
            [
                cv.resize(
                    np.rot90(read(path), turn), (320, 160), interpolation=cv.INTER_AREA
                )
                for path in paths(g)
            ]
        )

    learned = fit_normal(load("train"), load("val"), seed)
    if learned is None:
        return None
    cut, refs, views = learned
    records = {}
    for g in GROUPS:
        ims = load(g)
        for path, (direct, learned) in zip(
            paths(g), views(ims, [boxes(im, cut) for im in ims]), strict=True
        ):
            opts = [infer(direct, refs[0])[1], *infer(learned, refs[1])]
            if not any(m.any() for m in opts):
                continue
            shape = read(path).shape[:2]
            truth = (
                np.zeros(shape, bool)
                if g == "good"
                else load_mask(root, g, path, shape)
            )
            masks = [
                cv.resize(
                    np.uint8(np.rot90(m, -turn)),
                    shape[::-1],
                    interpolation=cv.INTER_NEAREST,
                )
                > 0
                for m in opts
            ]
            records[g + "/" + path.stem] = [
                int(truth.sum()),
                [count(m, truth)[1:] for m in masks],
            ]
    return {
        "rate": rate,
        "turn": turn,
        "cut": cut,
        "references": refs,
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

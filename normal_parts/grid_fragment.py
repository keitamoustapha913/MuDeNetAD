"""Match a surviving fragment to synthetic breaks of an aligned normal object."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .grid_instances import (
    GROUPS,
    align,
    count,
    lattice,
    patch,
    read,
    sections,
    thumbnail,
)


def prototypes(t):
    z = np.ptp(t, 2).astype("f")
    body = z > 65
    y, x = np.indices(z.shape)
    if not body.any():
        return None
    start, end = np.where(body)[1].min(), np.where(body)[1].max()
    if end - start <= 7:
        return None
    needle = (x > end) & (t[:, :, 2] > 55)
    data = []
    for side in [0, 1, -1]:
        for cut in [0] if not side else range(start + 5, end - 2):
            visible = body if not side else body & ((x - cut) * side >= 0)
            v = visible * z
            cen = np.array([(v * x).sum(), (v * y).sum()]) / v.sum()
            for deg in range(0, 360, 5):
                M = cv.getRotationMatrix2D(tuple(cen), deg, 1)
                M[:, 2] += 24 - cen

                def warp(a, M=M):
                    return cv.warpAffine(a.astype("f"), M, (49, 49))

                vc = warp(v)[8:41, 8:41]
                item = warp(needle)
                data.append(
                    (
                        side,
                        cut,
                        deg,
                        vc / np.linalg.norm(vc),
                        item / (item.sum() + 1e-6),
                        M,
                    )
                )
    return body, needle, data


def extract(im, cell):
    l, t, r, b = cell
    crop = im[t:b, l:r]
    z = np.ptp(crop, 2).astype("f")
    n, L, st, _ = cv.connectedComponentsWithStats(np.uint8(z > 65))
    if n < 2:
        return None
    k = st[1:, 4].argmax() + 1
    fg = L == k
    y, x = np.where(fg)
    p = (float(np.average(x, weights=z[fg])), float(np.average(y, weights=z[fg])))
    v = cv.getRectSubPix(
        cv.copyMakeBorder(z * fg, 20, 20, 20, 20, cv.BORDER_CONSTANT),
        (33, 33),
        (p[0] + 20, p[1] + 20),
    )
    a = cv.getRectSubPix(
        cv.copyMakeBorder(crop[:, :, 2], 24, 24, 24, 24, cv.BORDER_CONSTANT, value=30),
        (49, 49),
        (p[0] + 24, p[1] + 24),
    )
    return (
        np.array(p) + [l, t],
        v.ravel() / np.linalg.norm(v),
        np.clip((a.astype("f").ravel() - 34) / 46, 0, 1),
        len(x),
    )


def decoder_windows(body, needle):
    """Use the color extent for input and include the normal extension in the target."""
    y, x = np.where(body)
    h, w = body.shape
    rows = slice(max(0, y.min() - 3), min(h, y.max() + 4))
    left = max(0, x.min() - 4)
    cols = slice(left, min(w, x.max() + 5))
    target = slice(left, np.where(body | needle)[1].max() + 1)
    valid = np.ones_like(body)
    if needle.any():
        ry = np.where(needle)[0]
        valid[:, x.max() + 1 :] = False
        valid[max(0, ry.min() - 1) : ry.max() + 2, x.max() + 1 :] = True
    return rows, cols, target, valid


def train_decoder(bank, seed, model):
    torch.manual_seed(seed)
    nn = torch.nn
    body, needle = model[:2]
    rows, cols, target_cols, valid = decoder_windows(body, needle)
    x = torch.tensor(np.ptp(bank[:, rows, cols], 3), dtype=torch.float32) / 255
    fg = torch.tensor((bank[:, rows, target_cols, 2] > 65) & valid[rows, target_cols])
    cuts = sorted({d[1] - cols.start for d in model[2] if d[0]})
    net = nn.Sequential(
        nn.Flatten(),
        nn.Linear(x.shape[1] * x.shape[2], 64),
        nn.ReLU(),
        nn.Linear(64, fg.shape[1] * fg.shape[2]),
    )
    opt = torch.optim.Adam(net.parameters(), lr=0.004)
    for _ in range(240):
        idx = torch.randint(len(x), (64,))
        k = torch.randint(cuts[0], cuts[-1] + 1, (64, 1, 1))
        hide = (torch.arange(fg.shape[2])[None, None, :] < k) ^ (
            torch.rand(64, 1, 1) < 0.5
        )
        a = x[idx] * (~hide[:, :, : x.shape[2]])
        target = (fg[idx] & hide).float()
        out = net(a).reshape_as(target)
        loss = nn.functional.binary_cross_entropy_with_logits(out, target)
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net, rows, cols, target_cols


def decode(decoder, im, M):
    net, rows, cols, target_cols = decoder
    z = cv.warpAffine(
        np.ptp(im, 2), M, (57, 57), flags=cv.INTER_LINEAR | cv.WARP_INVERSE_MAP
    )[rows, cols]
    h = np.zeros((57, 57), "f")
    h[rows, target_cols] = (
        net(torch.tensor(z[None], dtype=torch.float32) / 255)
        .sigmoid()
        .detach()
        .numpy()
        .reshape(h[rows, target_cols].shape)
    )
    return h


def search(ims, xy, model):
    body, _, data = model
    vectors = np.stack([d[3].ravel() for d in data])
    tails = np.stack([d[4].ravel() for d in data])
    sides = np.array([d[0] for d in data])
    entries = []
    for i, im in enumerate(ims):
        for cell in sections(im, xy)[0]:
            row = extract(im, cell)
            if row is not None and 0.27 * body.sum() <= row[3] <= 0.91 * body.sum():
                entries.append((i, *row[:3]))
    found = {}
    if not entries:
        return found
    raw = np.stack([e[2] for e in entries]) @ vectors.T
    support = np.stack([e[3] for e in entries]) @ tails.T
    # Give credit for a visible extension only when the hypothesis retains it.
    scores = raw + 0.18 * (support - 0.4) * (sides >= 0)
    intact = scores[:, sides == 0].max(1)
    for k, (i, p, _, _) in enumerate(entries):
        best = scores[k].argmax()
        gain = round(float(scores[k, best] - intact[k]), 5)
        if gain > found.get(i, (0,))[0]:
            found[i] = (gain, p, data[best])
    return found


def partition(body, needle, side, cut):
    x = np.arange(body.shape[1])
    visible = body & ((x - cut) * side >= 0)
    return visible, (body & ~visible) | (needle & (side < 0))


def predict(im, model, match, net):
    gain, p, (side, cut, _, _, _, M) = match
    M = M.copy()
    M[:, 2] += p - 24
    observed, missing = partition(*model[:2], side, cut)
    decoded = decode(net, im, M)
    size = (2 * im.shape[1], 2 * im.shape[0])
    masks = [
        np.uint8(cv.warpAffine(m.astype("f"), M * 2, size) > 0.3)
        for m in (observed, decoded, missing)
    ]
    return gain, side, cut, masks


def normal_grid(train):
    xy = lattice(train.mean(0), 15, 20)
    if xy is None or any(
        a[0] < 8 or a[-1] >= length - 8 or np.diff(a).min() < 30
        for a, length in zip(xy, train.shape[1:3][::-1], strict=True)
    ):
        return None

    crops = []
    for im in train[:100]:
        for cell in sections(im, xy)[0]:
            crop = patch(im, cell)
            if (np.ptp(crop, 2) > 65).sum() >= 2:
                crops.append(align(crop))
    if not crops:
        return None
    bank = np.stack(crops)
    model = prototypes(np.median(bank, axis=0).astype("B"))
    if model is None:
        return None
    return xy, bank, model


def fit(train, val, seed):
    grid = normal_grid(train)
    if grid is None:
        return None
    xy, bank, model = grid
    gains = [m[0] for group in (train, val) for m in search(group, xy, model).values()]
    limit = max(0.05, 2 * max(gains, default=0))
    return xy, model, train_decoder(bank, seed, model), limit, len(bank)


def grid_loader(root, train, images):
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

    return paths, load


def collect(root, seed, train=None, images=None):
    loader = grid_loader(root, train, images)
    if loader is None:
        return None
    paths, load = loader
    fitted = fit(load("train"), load("val"), seed)
    if fitted is None:
        return None

    xy, model, net, limit, counts = fitted
    records = {}
    for g in GROUPS:
        files = paths(g)
        ims = load(g)
        for i, match in search(ims, xy, model).items():
            if match[0] <= limit:
                continue
            path = files[i]
            raw = read(path)
            peak, side, cut, opts = predict(ims[i], model, match, net)
            shape = raw.shape[:2]
            truth = (
                np.zeros(shape, bool)
                if g == "good"
                else load_mask(root, g, path, shape)
            )
            masks = [
                cv.resize(m, shape[::-1], interpolation=cv.INTER_NEAREST) > 0
                for m in opts
            ]
            records[g + "/" + path.stem] = [
                peak,
                side,
                int(cut),
                int(truth.sum()),
                [count(m, truth)[1:] for m in masks],
            ]
    return {"limit": limit, "examples": counts, "images": records}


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

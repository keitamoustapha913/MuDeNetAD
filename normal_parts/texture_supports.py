"""Learn support locations from repeated smooth islands without a color cutoff."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch
from torch import nn

from . import path_palette as palette
from . import path_student as student
from .data import read
from .role_vacancy_check import GROUPS


def small(im):
    return cv.resize(im, None, fx=0.5, fy=0.5, interpolation=cv.INTER_AREA)


def channels(im):
    gray = small(cv.cvtColor(im, cv.COLOR_BGR2GRAY)).astype("f")
    smooth = cv.blur(gray, (7, 7))
    variance = cv.blur(gray**2, (7, 7)) - smooth**2
    return np.dstack((smooth, variance.clip(0) ** 0.5))


def pair(a):
    g = np.uint8(cv.blur(a[..., 1], (17, 17)))
    _, mask = cv.threshold(g, 0, 1, cv.THRESH_OTSU + cv.THRESH_BINARY_INV)
    _, lab, stats, _ = cv.connectedComponentsWithStats(mask)
    ix = np.argsort(-stats[1:, 4]) + 1
    if len(ix) < 2 or (len(ix) > 2 and stats[ix[1], 4] <= 2 * stats[ix[2], 4]):
        return None
    bb = stats[ix[:2]]
    gap = np.max(bb[:, :2], 0) - np.min(bb[:, :2] + bb[:, 2:4], 0)
    if gap.max() <= 0:
        return None
    return int(gap.argmax()), ((lab == ix[0]) | (lab == ix[1]))


@torch.random.fork_rng(devices=[])
def train(images, seed):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    rows = []
    votes = [0, 0]
    for im in images:
        a = channels(im)
        obs = pair(a)
        if obs is None:
            continue
        axis, fg = obs
        votes[axis] += 1
        for i, support in enumerate([~fg, fg]):
            y, x = np.where(support)
            idx = rng.integers(len(y), size=512)
            rows.append(np.column_stack([a[y[idx], x[idx]], np.full(512, i)]))
    if max(votes) <= len(images) / 2:
        return votes, None
    samples = torch.from_numpy(np.concatenate(rows).astype("f"))
    net = nn.Sequential(
        nn.Linear(2, 32), nn.SiLU(), nn.Linear(32, 32), nn.SiLU(), nn.Linear(32, 1)
    )
    opt = torch.optim.Adam(net.parameters(), lr=0.01)
    for _ in range(500):
        z = samples[torch.randint(len(samples), (1024,))]
        loss = nn.functional.binary_cross_entropy_with_logits(
            net(z[:, :2] / 64 - 1)[:, 0], z[:, 2]
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
    y, x = np.indices((256, 256))
    with torch.no_grad():
        lookup = (
            net(torch.tensor(np.dstack((y, x)), dtype=torch.float32) / 64 - 1)[..., 0]
            .sigmoid()
            .numpy()
        )
    return votes, lookup


def field(im, lookup):
    a = channels(im).round().astype("uint8")
    return lookup[a[..., 0], a[..., 1]]


def bounds(im, lookup):
    m = field(im, lookup)
    profile = cv.blur((m > 0.95).sum(0).astype("f")[None], (7, 1))
    _, thr = cv.threshold(
        cv.normalize(profile, None, 0, 255, cv.NORM_MINMAX).astype("uint8"),
        0,
        1,
        cv.THRESH_OTSU,
    )
    _, _, stats, _ = cv.connectedComponentsWithStats(thr)
    if len(stats) < 3:
        return None
    a, b = sorted(stats[np.argsort(-stats[1:, 4])[:2] + 1].tolist())
    left, right = a[0] + a[2] + 6, b[0] - 6
    if right - left < 48:
        return None
    return left, right


def cropper(lookup):
    def crop(im):
        span = bounds(im, lookup)
        if span is None:
            return None
        start, stop = span
        return start, small(im)[:, start:stop]

    return crop


def prepare(root, seed):
    train_images = [read(p) for p in sorted(root.glob("train/good/*.png"))]
    votes, lookup = train(train_images, seed)
    meta = {"votes": votes, "count": len(train_images)}
    if lookup is None:
        return meta, None
    k = int(np.argmax(votes))
    images = {
        "train": [np.rot90(im, k) for im in train_images],
        "validation": [
            np.rot90(read(p), k) for p in sorted(root.glob("validation/good/*.png"))
        ],
    }
    crop = cropper(lookup)
    targets = palette.targets(images, cropper=crop)
    if targets is None:
        return meta, None
    return meta, (k, images, lookup, *targets)


def learn(root, seed):
    _, data = prepare(root, seed)
    if data is None:
        return None
    turns, images, lookup, _, labels = data
    crop = cropper(lookup)
    model = palette.fit(images, labels, seed)
    floor, _ = palette.calibrate(images, labels, model, cropper=crop)
    net, detector, width = model

    def predict(im, previous):
        if previous.any():
            return previous
        oriented = np.rot90(im, turns)
        patch = crop(oriented)
        if patch is None:
            return previous
        path = student.decode(net, *patch, width, True, 0.65, floor)
        return np.rot90(
            palette.surface.localize(
                detector,
                oriented,
                path,
                max(1, round(width * 0.4)),
                np.rot90(previous, turns),
            ),
            -turns,
        )

    return predict


def collect(root):
    records = {}
    for seed in (42, 7):
        meta, data = prepare(root, seed)
        records[str(seed)] = meta
        if data is None:
            if max(meta["votes"]) * 2 <= meta["count"]:
                records["7"] = meta.copy()
                break
            continue
        turns, images, lookup, prior, labels = data
        model = palette.fit(images, labels, seed)
        for g in GROUPS:
            images[g] = [
                np.rot90(read(f), turns)
                for f in sorted((root / "test" / g).glob("*.png"))
            ]
        meta["result"] = palette.evaluate(
            root, turns, images, prior, labels, {seed: model}, cropper=cropper(lookup)
        )
    return records


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    args = parser.parse_args()
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    print(
        json.dumps(
            {r.name: collect(r) for r in args.roots},
            separators=(",", ":"),
            allow_nan=False,
        )
    )

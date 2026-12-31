"""Learn masked length predictions from unordered normal component sets."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch
from torch import nn

from localization_metrics import load_mask

from . import extent_sets as ext
from .data import read
from .logical_scan_check import count
from .mobile_partners import outline, width
from .role_vacancy_check import GROUPS


def groups(rows, sizes, *, levels=3):
    d = abs(rows[:, :1] / sizes - 1)
    ids = np.flatnonzero(d.min(1) < 0.06)
    r = rows[ids]
    kind = d[ids].argmin(1)
    c = r[:, 2:4]
    v = r[:, :1] * np.c_[np.cos(r[:, 4]), np.sin(r[:, 4])] / 2
    dist = np.linalg.norm(c[:, None] - c, axis=-1)
    axis = np.minimum(
        np.linalg.norm(v[:, None] - v, axis=-1), np.linalg.norm(v[:, None] + v, axis=-1)
    )
    agree = dist + axis < 0.15 * min(sizes)
    result = []
    for i in np.argsort(-agree.sum(1)):
        if all(dist[i, j] > 0.32 * min(sizes) for j in result):
            result.append(i)
    return [
        (int(kind[i]), ids[agree[i]])
        for i in result
        if len(np.unique(r[agree[i], 5])) >= levels
    ]


def contexts(items, classes):
    codes = torch.as_tensor(items, dtype=torch.long)
    one = nn.functional.one_hot(codes, classes).float()
    return one.sum(0) - one, codes


@torch.random.fork_rng(devices=[])
def learn(sets, classes, seed):
    if not sets or classes < 2:
        return None
    n = int(np.bincount(list(map(len, sets))).argmax())
    stable = [row for row in sets if len(row) == n]
    if n < 2 or len(stable) < max(12, 0.6 * len(sets)):
        return None
    x, y = [
        torch.cat(items)
        for items in zip(*(contexts(row, classes) for row in stable), strict=True)
    ]
    torch.manual_seed(seed)
    net = nn.Sequential(nn.Linear(classes, 24), nn.SiLU(), nn.Linear(24, classes))
    opt = torch.optim.Adam(net.parameters(), lr=0.025)
    for _ in range(150):
        loss = nn.functional.cross_entropy(net(x), y)
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval(), n, len(stable)


def samples(image, view, items, span, stretch=1.0):
    # Keep one end fixed and sample the proposed length in both directions.
    indices = np.concatenate([2 * ids for _, ids in items])
    indices = np.column_stack((indices, indices + 1)).reshape(-1)
    rows, origin, direction, _ = view
    axis = direction[indices]
    side = axis[:, ::-1] * [1, -1]
    across = np.linspace(-0.75, 0.75, 13)[:, None, None, None] * span
    along = (
        np.linspace(-0.08, 1.08, 48)[None, :, None] * rows[indices, :1, None] * stretch
    )
    grid = origin[indices, None] + axis[:, None] * along + side[:, None] * across
    gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
    patches = cv.remap(gray, grid.reshape(-1, 48, 2).astype("f"), None, cv.INTER_LINEAR)
    return (
        torch.from_numpy(
            patches.reshape(13, len(indices), 48).transpose(1, 0, 2).copy()
        ).float()[:, None]
        / 128
        - 1
    )


@torch.random.fork_rng(devices=[])
def verifier(bank, seed):
    torch.manual_seed(seed)
    net = nn.Sequential(
        nn.Conv2d(1, 8, 3, 2, 1),
        nn.SiLU(),
        nn.Conv2d(8, 16, 3, 2, 1),
        nn.SiLU(),
        nn.Flatten(),
        nn.Linear(16 * 4 * 12, 1),
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.004)
    for _ in range(320):
        batch = torch.cat(
            [
                v[torch.randint(len(v), (n,))]
                for v, n in zip(bank, (64, 32, 32), strict=True)
            ]
        )
        pred = net(batch + 0.05 * torch.randn_like(batch)).flatten()
        loss = (
            nn.functional.softplus(-pred[:64]).mean()
            + nn.functional.softplus(pred[64:]).mean()
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval()


@torch.no_grad()
def quality(net, patches, items):
    scores = net(patches).flatten().reshape(-1, 2).mean(1)
    chunks = scores.split([len(ids) for _, ids in items])
    return float(min(nn.functional.softplus(v).max() for v in chunks))


@torch.no_grad()
def infer(model, view, items, sizes, span, image):
    shape = image.shape[:2]
    net, n, forward, verify = model
    if len(items) != n:
        return None
    labels = [k for k, _ in items]
    x, y = contexts(labels, len(sizes))
    prob = net(x).softmax(-1)
    target = prob.argmax(1)
    wrong = torch.where(target != y)[0].tolist()
    if not wrong:
        return None
    certainty = float((prob.max(1).values - prob[torch.arange(n), y])[wrong].min())
    strength = min(len(np.unique(view[0][2 * ids, 5])) for _, ids in items)
    weights = forward(torch.from_numpy(view[3][:, None, :, :20])).flatten().numpy()
    bright = view[3][:, :, 5:9].mean((1, 2))
    predictions = [np.zeros(shape, bool) for _ in range(2)]
    for j in wrong:
        k, ids = items[j]
        limits = np.sort(sizes[[k, int(target[j])]])
        for m, w in zip(predictions, (bright, weights), strict=True):
            votes = w[2 * ids] - w[2 * ids + 1]
            anchor = 2 * ids[np.argmax(abs(votes))]
            m |= outline(view, [anchor], limits, span, shape, w)
    patches = samples(image, view, items, span)
    light = patches[:, 0, 4:9, 6:-6].mean(1).amin(1).reshape(-1, 2).mean(1) + 1
    continuity = float(
        min(v.max() for v in light.split([len(ids) for _, ids in items]))
    )
    return [
        certainty * strength,
        certainty * continuity,
        certainty * quality(verify, patches, items),
    ], predictions


def discover_sizes(rows, *, minimum=2):
    modes = ext.modes(rows)
    if len(modes) < minimum:
        return None
    return np.array(
        [
            np.median(np.concatenate([r[abs(r[:, 0] / m - 1) < 0.06, 0] for r in rows]))
            for m in modes
        ]
    )


def fit_normal(images, validation, seeds=(42, 7)):
    sizes = discover_sizes([ext.proposals(im) for im in images])
    if sizes is None:
        return None

    def observe(im):
        v = ext.crops(im, ext.proposals(im, min_ratio=1.65), sizes.min())
        return v, groups(v[0][::2], sizes)

    train = [observe(im) for im in images]
    examples = [p for v, _ in train if (p := ext.examples(v, sizes)) is not None]
    if not examples or not any(len(p[1]) for p in examples):
        return None
    _, span = width([v for v, _ in train], sizes)
    if not 0 < span < min(sizes):
        return None
    val_images = validation
    val = [observe(im) for im in val_images]
    sets = [[k for k, _ in items] for _, items in train]
    records = {"sizes": sizes.tolist(), "width": span, "total": len(train)}
    models = {}
    for seed in seeds:
        learned = learn(sets, len(sizes), seed)
        if learned is None:
            return None
        net, n, stable = learned
        bank = [
            torch.cat(
                [
                    samples(im, v, items, span, factor)
                    for im, (v, items) in zip(images, train, strict=True)
                    if len(items) == n
                ]
            )
            for factor in (1.0, 0.72, 1.36)
        ]
        model = net, n, ext.learn(examples, seed), verifier(bank, seed)
        models[seed] = model
        normals = [
            r[0]
            for im, (v, items) in zip(images + val_images, train + val, strict=True)
            if (r := infer(model, v, items, sizes, span, im)) is not None
        ]
        records[seed] = {
            "count": n,
            "stable": stable,
            "limits": np.max([[0.0] * 3] + normals, axis=0).tolist(),
            "images": {},
        }
    return observe, models, records, sizes, span


def collect(root):
    images = [read(p) for p in sorted(root.glob("train/good/*.png"))[::3]]
    validation = [read(p) for p in sorted(root.glob("validation/good/*.png"))]
    fitted = fit_normal(images, validation)
    if fitted is None:
        return None
    observe, models, records, sizes, span = fitted
    for group in GROUPS:
        for path in sorted((root / "test" / group).glob("*.png")):
            im = read(path)
            v, items = observe(im)
            for seed, model in models.items():
                result = infer(model, v, items, sizes, span, im)
                if result is None:
                    continue
                score, predictions = result
                truth = (
                    np.zeros_like(predictions[0])
                    if group == "good"
                    else load_mask(root, group, path, im.shape[:2])
                )
                records[seed]["images"][group + "/" + path.stem] = [
                    score,
                    int(truth.sum()),
                    [count(m, truth)[1:] for m in predictions],
                ]
    return records


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    args = parser.parse_args()
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    print(json.dumps({p.name: collect(p) for p in args.roots}, allow_nan=False))

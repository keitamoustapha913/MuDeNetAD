"""Predict every region from its peers after discovering recurring spatial centers."""

import argparse
from pathlib import Path

import cv2 as cv
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from torch import nn
from torch.nn import functional as F

from localization_metrics import load_mask

from . import site_grid_resolution as gr
from . import site_set_completion as sets
from . import site_transfer_residual as tr
from .site_set_completion_check import report


def proposals(train):
    group = sets.discover(train)
    if group is None:
        raise ValueError("No recurring set discovered")
    masks = []
    for image in train:
        _, regions, ids = group.regions(image)
        if len(ids) == group.count:
            masks.append(
                np.stack(
                    [
                        cv.resize(
                            (regions == i).astype("f"),
                            (32, 32),
                            interpolation=cv.INTER_AREA,
                        )
                        for i in ids
                    ]
                )
            )
    if not masks:
        raise ValueError("No complete sets for alignment")
    return np.stack(masks)


def partition(masks):
    yx = np.indices((32, 32), dtype="f").reshape(2, -1).T
    flat = masks.reshape(*masks.shape[:2], -1)
    centers = (flat @ yx) / flat.sum(2, keepdims=True)
    ref = centers[0].copy()
    for _ in range(5):
        ids = [
            linear_sum_assignment(((ref[:, None] - p) ** 2).sum(2))[1] for p in centers
        ]
        ref = np.median(np.stack([p[i] for p, i in zip(centers, ids, strict=True)]), 0)
    return ((yx[:, None] - ref) ** 2).sum(2).argmin(1)


def cell_features(images):
    b = images.reshape(-1, 32, 4, 32, 4, 3).astype("f")
    b = b.transpose(0, 1, 3, 2, 4, 5).reshape(len(b), 1024, 16, 3)
    return np.concatenate([b.mean(2), b.std(2)], 2)


def split_input(z, labels):
    k = int(labels.max() + 1)
    cell = np.arange(1024)
    dest = labels * 64 + cell // 128 * 8 + (cell % 32) // 4
    x = torch.zeros(len(z), k * 64, 6)
    x.index_add_(1, torch.from_numpy(dest), z)
    return x.reshape(len(z), k, -1) / 16


@torch.random.fork_rng(devices=[])
def territory_fit(train, query, labels, seed, shuffled=False, steps=160):
    torch.manual_seed(seed)
    mean = train.mean(0)
    std = train.std(0).clip(3)
    z = torch.from_numpy((np.concatenate([train, query]) - mean) / std)
    x = split_input(z.clamp(-4, 4), labels)
    enc = nn.Linear(x.size(-1), 24, bias=False)
    readout = nn.Parameter(torch.randn(1024, 6, 24) * 0.03)
    opt = torch.optim.AdamW([readout, *enc.parameters()], lr=0.005)

    def forward(data):
        parts = enc(data)
        h = F.silu(parts.sum(1, keepdim=True) - parts)
        return torch.einsum("bnd,ncd->bnc", h[:, labels], readout)

    for _ in range(steps):
        ids = torch.randint(len(train), (24,))
        pred = forward(x[ids.roll(1) if shuffled else ids])
        loss = F.smooth_l1_loss(pred, z[ids])
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        guess = torch.cat([forward(b) for b in x[len(train) :].split(32)])
        return z[len(train) :].numpy(), guess.numpy()


def scores(z, guess, n, loo):
    if not 2 <= n < len(z):
        raise ValueError("Need at least two validation images and one query")
    err = z - guess
    ss = err[:n] ** 2
    rms = np.sqrt(ss.mean(0)).clip(0.5)
    normalized = err / rms
    if loo:
        other = (ss.sum(0) - ss) / (n - 1)
        normalized[:n] = err[:n] / np.sqrt(other.clip(0.25))
    return np.linalg.norm(normalized, axis=-1).reshape(len(z), 32, 32)


def alarms(score, n):
    multi = np.stack([np.stack([cv.blur(f, (k, k)) for f in score]) for k in (1, 3, 7)])
    valmax = multi[:, :n].max((1, 2, 3))
    normed = (multi / valmax[:, None, None, None].clip(0.001)).max(0)[n:]
    return tr.expand(normed - 0.5, normed > 1)


def strips(labels):
    return np.arange(1024) % 32 * (labels.max() + 1) // 32


def compare(train, val, test, labels, seed):
    query = np.concatenate([val, test])
    n = len(val)
    z, pred = territory_fit(train, query, labels, seed)
    _, shuff = territory_fit(train, query, labels, seed, True)
    _, straight = territory_fit(train, query, strips(labels), seed)
    opts = [np.zeros_like(z), shuff, pred, straight]
    mses = [float(((z[:n] - g[:n]) ** 2).mean()) for g in opts]
    masks = [alarms(scores(z, g, n, loo), n) for loo in (False, True) for g in opts]
    return np.stack(masks, 1), mses


def whiten(train, z, pred, n):
    x = (train - train.mean(0)) / train.std(0).clip(3)
    gram = np.einsum("nkd,nke->kde", x, x) / len(x)
    vals, vecs = np.linalg.eigh(gram)
    residual = z - pred

    def score(data, ridge):
        o = np.einsum("nkd,kde->nke", data, vecs)
        energy = (o**2 / (vals.clip(0) + ridge)).sum(2)
        return np.sqrt(energy).reshape(len(data), 32, 32)

    def norm(data):
        return np.linalg.norm(data, axis=2).reshape(len(data), 32, 32)

    return np.stack(
        [
            alarms(a, n)
            for a in [
                norm(z),
                norm(residual),
                score(z, 0.1),
                score(residual, 0.1),
                score(z, 0.01),
                score(residual, 0.01),
            ]
        ],
        1,
    )


def compare_scales(train, val, test, labels, seed):
    query = np.concatenate([val, test])
    n = len(val)
    z, pred = territory_fit(train, query, labels, seed)
    err = z - pred
    ss = err[:n] ** 2
    robust = np.median(abs(err[:n]), 0) * 1.4826
    local = np.sqrt(
        np.stack([cv.blur(f.reshape(32, 32), (3, 3)) for f in ss.mean(0).T])
        .reshape(6, 1024)
        .T
    )
    extras = [
        alarms(
            np.linalg.norm(err / scale.clip(0.5), axis=-1).reshape(len(z), 32, 32), n
        )
        for scale in (robust, local)
    ]
    return np.concatenate([whiten(train, z, pred, n), np.stack(extras, 1)], 1), [
        float((err[:n] ** 2).mean())
    ]


def run(roots, scales=False):
    experiment = compare_scales if scales else compare
    totals = {42: [], 7: []}
    categories = []
    for root in roots:
        train, validation, test = gr.read_grids(root)
        masks = proposals(train)
        labels = partition(masks)
        print(root.name, "complete sets and member count", masks.shape[:2], flush=True)
        cells = [cell_features(images) for images in (train, validation, test)]
        paths = sorted(root.glob("test/*/*.png"))
        shape = gr.read(paths[0]).shape[:2]
        names = [p.parent.name for p in paths]
        categories.extend(names)
        truth = [
            None
            if p.parent.name == "good"
            else load_mask(root, p.parent.name, p, shape)
            for p in paths
        ]
        for seed, rows in totals.items():
            maps, errors = experiment(*cells, labels, seed)
            print(root.name, seed, "validation MSE", np.round(errors, 5), flush=True)
            counts = gr.compare_masks(maps.repeat(4, 2).repeat(4, 3), truth, shape)
            rows.append(counts)
            report(f"{root.name} {seed}", counts, names)
    for seed, rows in totals.items():
        report(f"all {seed}", np.concatenate(rows), categories)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    torch.set_num_threads(1)
    cv.setNumThreads(1)
    parser.add_argument(
        "--scales",
        action="store_true",
        help="Compare normal error scales and feature whitening",
    )
    args = parser.parse_args()
    run(args.roots, args.scales)

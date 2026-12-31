"""Refine repeated-length masks using both ends of each aligned part."""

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
from .length_alignment import coordinates, crop, poses_for, render
from .length_completion import contexts, groups, learn
from .length_continuity import prepare
from .logical_scan_check import count
from .role_vacancy_check import GROUPS


def examples(images, rows, sizes, *, inventory=(0, 1)):
    xs, ys = [], []
    for im, r in zip(images, rows, strict=True):
        items = groups(r, sizes)
        if tuple(sorted(k for k, _ in items)) != inventory:
            continue
        gray = cv.cvtColor(im, cv.COLOR_BGR2GRAY)
        for _, ids in items:
            oriented = np.repeat(r[ids], 2, 0)
            oriented[1::2, 4] += np.pi
            origin, axis = coordinates(oriented)
            p = crop(gray, origin, axis, sizes.min())
            wide = p[:, [4, 5, 11, 12], 5:9].mean((1, 2))
            xs.append(p[:, :, :18])
            ys.append(wide > wide[np.arange(len(wide)) ^ 1])
    if not xs:
        return None
    return torch.tensor(np.concatenate(xs), dtype=torch.float32)[
        :, None
    ] / 128 - 1, torch.tensor(np.concatenate(ys)).float()


@torch.random.fork_rng(devices=[])
def fit(x, y, seed):
    torch.manual_seed(seed)
    net = nn.Sequential(
        nn.Conv2d(1, 8, 3, 2, 1),
        nn.SiLU(),
        nn.Conv2d(8, 12, 3, 2, 1),
        nn.SiLU(),
        nn.Flatten(),
        nn.Linear(12 * 5 * 5, 1),
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.004)
    for _ in range(180):
        ix = torch.randint(len(y), (64,))
        loss = nn.functional.binary_cross_entropy_with_logits(
            net(x[ix] + torch.randn_like(x[ix]) * 0.06).flatten(), y[ix]
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval()


def correlation(patches, reference, ratio):
    end = round((0.1 + ratio) * 59 / 1.75)
    x = patches[:, :, 2 : end + 2].astype("f")
    z = reference[:, 2 : end + 2]
    x -= x.mean((1, 2), keepdims=True)
    z = z - z.mean()
    return np.einsum("ijk,jk->i", x, z) / (
        np.sqrt((x * x).sum((1, 2)) * (z * z).sum()) + 1e-6
    )


@torch.no_grad()
def rank(patches, similarity, ratio, net, *, opposite=None):
    ids = np.argsort(similarity)[-60:]
    last = round((0.20 + ratio) * 59 / 1.75)
    if last >= patches.shape[-1]:
        if opposite is None:
            raise ValueError("Opposite endpoint outside the sampled patch")
        back = opposite[ids, :, :18]
    else:
        back = patches[ids, ::-1, last - 17 : last + 1][:, :, ::-1]
    x = np.concatenate([patches[ids, :, :18], back])
    prob = (
        net(torch.tensor(x[:, None], dtype=torch.float32) / 128 - 1)
        .sigmoid()
        .flatten()
        .numpy()
    )
    front, back = np.split(prob, 2)
    result = []
    for bonus in (front, front - back):
        scores = np.full_like(similarity, -np.inf)
        scores[ids] = similarity[ids] + 0.1 * bonus
        result.append(scores)
    return result


def joint(items, sizes, k, method):
    # Retain alternative poses if the best two explain the same object.
    candidates = []
    for i, (o, a, scores) in enumerate(items):
        s = scores[method]
        for j in np.argsort(-s)[:100]:
            if np.isfinite(s[j]):
                candidates.append((float(s[j]), i, o[j], a[j]))
    if not candidates:
        return None
    candidates.sort(key=lambda q: -q[0])
    centers = np.stack([o + a * sizes[k] / 2 for _, _, o, a in candidates])
    ids = np.array([i for _, i, _, _ in candidates])
    best = None
    value = -np.inf
    for j, q in enumerate(candidates):
        if q[0] + candidates[0][0] <= value:
            break
        dist = np.linalg.norm(centers - centers[j], axis=1)
        valid = np.flatnonzero((ids != q[1]) & (dist > 0.32 * sizes.min()))
        if len(valid):
            other = candidates[valid[0]]
            if q[0] + other[0] > value:
                value = q[0] + other[0]
                best = [(s, o, a, None) for s, _, o, a in (q, other)]
    return best


def collect(root):
    data = prepare(root)
    if data is None:
        return None
    images, rows, sizes, sets, reference, span = data
    training = examples(images, rows, sizes)
    if training is None or max(sizes) / min(sizes) > 1.55:
        return None
    models = {}
    records = {}
    for seed in (42, 7):
        model = learn(sets, len(sizes), seed)
        if model is None or model[1] != 2:
            return None
        models[str(seed)] = (fit(*training, seed), model[0])
        records[str(seed)] = {}
    for group in GROUPS:
        for path in sorted((root / "test" / group).glob("*.png")):
            im = read(path)
            r = ext.proposals(im, min_ratio=1.65)
            items = groups(r, sizes, levels=2)
            if len(items) < 2 or len({k for k, _ in items}) != 1:
                continue
            k = items[0][0]
            ratio = sizes[k] / sizes.min()
            gray = cv.cvtColor(im, cv.COLOR_BGR2GRAY)
            poses = {s: [] for s in models}
            for _, ids in items:
                o, a = poses_for(r[ids], sizes)
                p = crop(gray, o, a, sizes.min())
                sim = correlation(p, reference[k], ratio)
                for s, (net, _) in models.items():
                    poses[s].append((o, a, [sim, *rank(p, sim, ratio, net)]))
            truth = (
                np.zeros_like(gray, bool)
                if group == "good"
                else load_mask(root, group, path, gray.shape)
            )
            labels = [k, k]
            x, _ = contexts(labels, len(sizes))
            for s, (_, inventory) in models.items():
                targets = inventory(x).argmax(1).tolist()
                if targets == labels:
                    continue
                masks = []
                for method in range(3):
                    pair = joint(poses[s], sizes, k, method)
                    if pair is None:
                        masks.append(None)
                    else:
                        mask = render(pair, sizes, labels, targets, span, gray.shape)
                        masks.append(count(mask, truth)[1:])
                records[s][group + "/" + path.stem] = [int(truth.sum()), masks]
    return records


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    args = parser.parse_args()
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    print(json.dumps({p.name: collect(p) for p in args.roots}, allow_nan=False))

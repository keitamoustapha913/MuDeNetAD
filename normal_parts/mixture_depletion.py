"""Learn partial loss of a recurring component from healthy material mixtures."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch
from torch import nn

from localization_metrics import load_mask

from . import region_mixture as regions
from .data import read
from .logical_scan_check import count
from .pose_shortfall import SEEDS
from .role_vacancy_check import GROUPS


def deplete(a, indices, retained):
    b = a.clone()
    b[torch.arange(len(a)), indices] *= retained
    return b / b.sum(1, keepdim=True).clamp_min(1.0e-12)


@torch.random.fork_rng(devices=[])
def fit(shares, seed):
    torch.manual_seed(seed)
    x = torch.from_numpy(shares)
    mu = x.mean(0)
    sd = x.std(0).clamp_min(0.01)
    net = nn.Sequential(
        nn.Linear(x.shape[1], 32),
        nn.SiLU(),
        nn.Linear(32, 32),
        nn.SiLU(),
        nn.Linear(32, 1),
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.004)
    for _ in range(600):
        a = x[torch.randint(len(x), (128,))]
        b = deplete(a, torch.randint(a.shape[1], (len(a),)), torch.rand(len(a)))
        z = net((torch.cat([a, b]) - mu) / sd)
        loss = nn.functional.softplus(torch.cat([z[:128], -z[128:]])).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval(), mu, sd


@torch.no_grad()
def scores(model, shares):
    net, mu, sd = model
    return net((torch.from_numpy(shares) - mu) / sd).flatten().numpy()


def fractions(model, x):
    return regions.mixture.fractions(model, x, np.ones(x.shape[:2], "f"))


def learn(root, seed, *, reference=lambda shares, n: shares.min(0)):
    def load(split):
        return np.stack(
            [
                regions.thumbnail(read(p))
                for p in sorted(root.glob(split + "/good/*.png"))
            ]
        )

    train = load("train")
    features = np.stack([regions.regions.features(im) for im in train])
    labels = regions.regions.discover(features)
    if labels is None:
        return None
    normal = np.concatenate([train, load("validation")])
    colors = np.stack([regions.hue_pair(im) for im in normal])
    parts = []
    for j in range(1, labels.max() + 1):
        x = colors[:, labels == j]
        groups = regions.mixture.fit(x[: len(train)], seed)
        shares = fractions(groups, x)
        net = fit(shares[: len(train)], seed)
        limit = float(scores(net, shares).max())
        parts.append((groups, net, limit, reference(shares, len(train))))
    return labels, parts


def inspect(image, trained):
    labels, parts = trained
    colors = regions.hue_pair(regions.thumbnail(image))
    rows = []
    for j, (groups, net, limit, floor) in enumerate(parts, 1):
        shares = fractions(groups, colors[labels == j][None])
        score = float(scores(net, shares)[0])
        reliable = floor >= 0.02
        ratio = (
            float(np.min(shares[0, reliable] / floor[reliable]))
            if reliable.any()
            else None
        )
        rows.append((score, ratio))
    return rows


def roles(rows, limits):
    learned = []
    half = []
    minimum = []
    for j, ((score, ratio), limit) in enumerate(zip(rows, limits, strict=True), 1):
        if score > limit:
            learned.append(j)
        if ratio is not None and ratio < 1:
            minimum.append(j)
            if ratio < 0.5:
                half.append(j)
    return half, minimum, learned


def mask(labels, ids, shape):
    return (
        cv.resize(
            np.isin(labels, ids).astype("B"),
            shape[::-1],
            interpolation=cv.INTER_NEAREST,
        )
        > 0
    )


def inspector(root, seed):
    trained = learn(root, seed)

    def predict(image, previous):
        if previous.any() or trained is None:
            return previous
        labels, parts = trained
        ids = roles(inspect(image, trained), [v[2] for v in parts])[-1]
        return mask(labels, ids, previous.shape) if ids else previous

    return predict


def record(root, seed):
    trained = learn(root, seed)
    if trained is None:
        return None
    labels, parts = trained
    limits = [v[2] for v in parts]
    test = {}
    for group in GROUPS:
        for path in sorted((root / "test" / group).glob("*.png")):
            image = read(path)
            rows = inspect(image, trained)
            ids = roles(rows, limits)
            if not any(ids):
                continue
            shape = image.shape[:2]
            truth = (
                np.zeros(shape, bool)
                if group == "good"
                else load_mask(root, group, path, shape)
            )
            test[group + "/" + path.stem] = [
                rows,
                [count(mask(labels, v, shape), truth) if v else None for v in ids],
            ]
    return {
        "areas": np.bincount(labels.ravel()).tolist(),
        "limits": limits,
        "test": test,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    roots = parser.parse_args().roots
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    print(
        json.dumps(
            {s: {r.name: record(r, s) for r in roots} for s in SEEDS},
            allow_nan=False,
            separators=(",", ":"),
        )
    )

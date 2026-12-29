"""Recheck whole-region assortment alarms with local component identity votes."""

import cv2 as cv
import numpy as np
import torch
from torch import nn

from .site_crowd import interiorvec, locate
from .site_material_codes import patches

METHODS = ("rough", "component", "unconditional", "conditional", "local_vote")


def positions(points, radius):
    y, x = np.mgrid[-7:8, -7:8]
    offsets = np.stack([x, y], 2)[x * x + y * y <= 49]
    return np.rint((points[:, :, None, :2] + offsets * radius / 8) / 8).astype(int)


def sample(images, points, radius):
    result = []
    for im, grid in zip(images, positions(points, radius), strict=True):
        field = patches(im)
        u, v = grid.transpose(2, 0, 1)
        result.append(
            field[v.clip(0, field.shape[0] - 1), u.clip(0, field.shape[1] - 1)]
        )
    return np.stack(result)


@torch.no_grad()
def labels(mix, images, points):
    features = np.stack(
        [
            interiorvec(im, row, mix.crowd.radius)
            for im, row in zip(images, points, strict=True)
        ]
    ).astype("f")
    values = (
        mix.net(torch.from_numpy((features - mix.center) / mix.scale))
        .squeeze(-1)
        .numpy()
    )
    return values.argsort(1).argsort(1) >= points.shape[1] - mix.expected


def fit(train, y, seed):
    x = torch.from_numpy(train).flatten(0, 1)
    mean = x.mean((0, 1))
    std = x.std((0, 1)).clip(0.0001)
    x = (x - mean) / std
    target = torch.tensor(y, dtype=torch.float32).flatten()
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        net = nn.Sequential(
            nn.Linear(x.shape[-1], 32),
            nn.SiLU(),
            nn.Linear(32, 16),
            nn.SiLU(),
            nn.Linear(16, 1),
        )
        opt = torch.optim.AdamW(net.parameters(), lr=0.01)
        for _ in range(400):
            a = torch.randint(len(target), (512,))
            b = torch.randint(x.shape[1], (512,))
            loss = nn.functional.binary_cross_entropy_with_logits(
                net(x[a, b]).flatten(), target[a]
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
    return net.eval(), mean, std


@torch.no_grad()
def identity(model, x):
    net, mean, std = model
    return net((torch.from_numpy(x) - mean) / std).squeeze(-1).mean(-1).numpy() > 0


def distances(train, val, test, groups, seed):
    scale = train.reshape(-1, train.shape[-1]).std(0).clip(1e-5)
    result = []
    for kind in (False, True):
        bank = train[groups[0] == kind].reshape(-1, len(scale)) / scale
        cv.setRNGSeed(seed)
        tree = cv.flann_Index(bank, {"algorithm": 1, "trees": 3})
        result.append(
            [
                tree.knnSearch(
                    x.reshape(-1, len(scale)) / scale, 1, params={"checks": 32}
                )[1].reshape(x.shape[:-1])
                for x in (val, test)
            ]
        )
    for conditional in (False, True):
        yield [
            np.where(g[:, :, None], b, a) if conditional else np.minimum(a, b)
            for a, b, g in zip(*result, groups[1:], strict=True)
        ]


def strength(scores):
    return np.sort(scores, axis=-1)[..., -5:].mean(-1)


def masks(points, radius, scores, limit, shape):
    j = strength(scores).argmax()
    grid = np.zeros(tuple((n + 7) // 8 for n in shape), "f")
    u, v = positions(points[None], radius)[0, j].T
    np.maximum.at(
        grid, (v.clip(0, grid.shape[0] - 1), u.clip(0, grid.shape[1] - 1)), scores[j]
    )
    y, x = np.indices(shape, dtype="f") / 8
    smooth = cv.remap(cv.blur(grid, (3, 3)), x, y, cv.INTER_LINEAR)
    out = smooth > 0.35 * smooth.max()
    whole = np.zeros(shape, "B")
    cv.circle(whole, tuple(np.rint(points[j, :2]).astype(int)), radius, 1, -1)
    return (
        whole.astype(bool),
        out,
        out if strength(scores[j]) > limit else np.zeros_like(out),
    )


def review(mix, images, groups, seed, previous, truth):
    result = {name: list(previous) for name in METHODS}
    k = mix.layouts.shape[1]
    pool = mix.crowd
    t, v, p = groups
    ids = [
        i
        for i, row in enumerate(previous)
        if row[2] == pool.part.sum() and (p[i, :, 2] > pool.limit).sum() == k
    ]
    if not ids:
        return result
    train, val, test = images
    a, b, c = [
        sample(ims, pts[:, :k], pool.radius)
        for ims, pts in ((train, t), (val, v), (test[ids], p[ids]))
    ]
    model = fit(a, labels(mix, train, t[:, :k]), seed)
    identities = [identity(model, x) for x in (a, b, c)]
    if not all(g.any() and (~g).any() for g in identities[:2]):
        return result
    if np.mean(identities[1].sum(1) == mix.expected) < 0.95:
        return result
    for use_type, (validation, queries) in zip(
        (False, True), distances(a, b, c, identities, seed), strict=True
    ):
        limit = np.percentile(strength(validation), 95)
        for i, classes, scores in zip(ids, identities[2], queries, strict=True):
            if classes.sum() != mix.expected:
                continue
            whole, local, selected = masks(
                p[i, :k], pool.radius, scores, limit, pool.part.shape
            )
            options = (
                {"component": whole, "conditional": local, "local_vote": selected}
                if use_type
                else {"unconditional": selected}
            )
            row = previous[i]
            for key, mask in options.items():
                result[key][i] = (*row[:2], mask.sum(), row[3], (mask & truth[i]).sum())
    return result


def extend(root, previous, mixtures):
    from localization_metrics import load_mask

    from .data import load_normals, read

    result = {s: dict.fromkeys(METHODS, v["rough"]) for s, v in previous.items()}
    if not mixtures:
        return result
    paths = sorted(root.glob("test/*/*.png"))
    images = (
        load_normals(root / "train/good"),
        load_normals(root / "validation/good"),
        np.stack([read(p) for p in paths]),
    )
    shape = images[2].shape[1:3]
    truth = [
        np.zeros(shape, bool)
        if p.parent.name == "good"
        else load_mask(root, p.parent.name, p, shape)
        for p in paths
    ]
    for s, mix in mixtures.items():
        groups = [locate(mix.crowd.detector, ims) for ims in images]
        result[s] = review(mix, images, groups, s, previous[s]["rough"], truth)
    return result

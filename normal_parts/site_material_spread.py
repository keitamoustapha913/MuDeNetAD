"""Learn how material substitutions spread relative to a discovered neighbor."""

import cv2 as cv
import numpy as np
import torch
from torch import nn

METHODS = ("relative_fallback", "mean_profile", "scattered", "spread")


def context_patch(fields):
    return np.stack(
        [np.dstack([cv.blur(f, (k, k)) for k in (1, 5, 11)]) for f in fields]
    )


def interiors(parts):
    return np.stack(
        [cv.erode(mask.astype("B"), np.ones((9, 9), "B")) > 0 for mask, _ in parts]
    )


def train_core(x, parts, s):
    """Train on interior patches with discovered region indices as labels."""
    cores = interiors(parts)
    X = torch.from_numpy(x[:, cores.any(0)]).flatten(0, 1)
    Y = torch.from_numpy(cores[:, cores.any(0)].argmax(0)).repeat(len(x))
    mu = X.mean(0)
    std = X.std(0).clip(min=1e-6)
    X = (X - mu) / std
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(s)
        net = nn.Sequential(
            nn.Linear(X.shape[-1], 48),
            nn.SiLU(),
            nn.Linear(48, 24),
            nn.SiLU(),
            nn.Linear(24, len(parts)),
        )
        opt = torch.optim.AdamW(net.parameters(), lr=0.005)
        for _ in range(500):
            idx = torch.randint(len(X), (512,))
            loss = nn.functional.cross_entropy(net(X[idx]), Y[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
    return net.eval(), mu, std


def train_spread(seed, *, pooled=False):
    """Simulate shifts or local changes (0), mixtures (1) and replacements (2)."""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        net = nn.Sequential(nn.Linear(8, 24), nn.SiLU(), nn.Linear(24, 3))
        opt = torch.optim.AdamW(net.parameters(), lr=0.01)
        d = torch.linspace(0, 1, 128)[None, :]
        for _ in range(400):
            f = torch.rand(512, 1) * 0.8 + 0.1
            shift = (d < f).float()
            profile = f + (d - 0.5) * torch.rand_like(f)
            mixed = (torch.rand_like(shift) < profile).float()
            labels = torch.randint(3, (512,))
            x = torch.where(labels[:, None] == 1, mixed, shift)
            x[labels == 2] = 1
            local = torch.exp(
                -0.5
                * ((d - torch.rand_like(f)) / (0.03 + 0.16 * torch.rand_like(f))) ** 2
            ) * torch.rand_like(f)
            pick = torch.rand(512)
            x[(labels == 0) & (pick < 0.5)] = local[(labels == 0) & (pick < 0.5)]
            x = x * 0.95 + 0.05 * torch.rand_like(x)
            pred = net(profile_input(x.reshape(512, 8, -1).mean(2), pooled))
            loss = nn.functional.cross_entropy(pred, labels)
            opt.zero_grad()
            loss.backward()
            opt.step()
        return net.eval()


def profile(model, fields, parts, j, k):
    """Average evidence of k in j over equally populated distance bands."""
    net, mu, std = model
    core = interiors(parts)[j]
    d = cv.distanceTransform((~parts[k][0]).astype("B"), cv.DIST_L2, 5)[core]
    with torch.no_grad():
        p = (
            net((torch.from_numpy(fields[:, core]) - mu) / std)
            .softmax(-1)
            .numpy()[:, :, k]
        )
    return np.stack([p[:, ix].mean(1) for ix in np.array_split(d.argsort(), 8)], 1)


def profile_input(x, pooled):
    return x.mean(1, keepdim=True).expand_as(x) if pooled else x


def participants(parts, mobile):
    if not parts:
        return []
    cores = interiors(parts)
    return [
        i
        for i, (mask, _) in enumerate(parts)
        if cores[i].sum() >= 8
        and not np.array_equal(
            cv.resize(
                mask.astype("B"), mobile.shape[::-1], interpolation=cv.INTER_NEAREST
            )
            > 0,
            mobile,
        )
    ]


def decisions(parts, mobile, features, seed):
    indices = participants(parts, mobile)
    if len(indices) < 2:
        return {}
    train, val, test = features
    classifier = train_core(train, parts, seed)
    data = np.concatenate([val, test])
    result = {name: np.zeros((len(test), len(parts)), bool) for name in METHODS[1:]}
    for pooled in (False, True):
        net = train_spread(seed, pooled=pooled)
        for i in indices:
            for j in indices:
                if i == j:
                    continue
                x = torch.from_numpy(profile(classifier, data, parts, i, j))
                with torch.no_grad():
                    p = net(profile_input(x, pooled)).softmax(-1).numpy()
                labels = p[len(val) :].argmax(1)
                for label in (1, 2):
                    active = (labels == label) & (
                        p[len(val) :, label] > p[: len(val), label].max()
                    )
                    for name, flags in result.items():
                        if (name == "mean_profile") != pooled or (
                            name == "scattered" and label == 2
                        ):
                            continue
                        flags[active, i] = True
                        if label == 1:
                            flags[active, j] = True
    return result


def replace(parts, flags, prior, truth):
    result = []
    for active, row, target in zip(flags, prior, truth, strict=True):
        if not active.any():
            result.append(row)
            continue
        grid = np.logical_or.reduce([parts[j][0] for j in np.flatnonzero(active)])
        mask = (
            cv.resize(
                grid.astype("B"), target.shape[::-1], interpolation=cv.INTER_NEAREST
            )
            > 0
        )
        result.append((*row[:2], mask.sum(), row[3], (mask & target).sum()))
    return result


def compare(parts, mobile, features, seed, prior, truth):
    result = dict.fromkeys(METHODS, prior)
    for name, flags in decisions(parts, mobile, features, seed).items():
        result[name] = replace(parts, flags, prior, truth)
    return result


def extend(root, previous, targets, mixtures):
    from localization_metrics import load_mask

    from .data import read
    from .site_material_codes import patches

    result = {
        s: dict.fromkeys(METHODS, v["relative_fallback"]) for s, v in previous.items()
    }
    if not mixtures:
        return result
    paths = sorted(root.glob("test/*/*.png"))
    shape = read(paths[0]).shape[:2]
    truth = [
        load_mask(root, p.parent.name, p, shape)
        if p.parent.name != "good"
        else np.zeros(shape, bool)
        for p in paths
    ]
    features = [
        context_patch([patches(read(p))[:, :, :6] for p in group])
        for group in (
            sorted(root.glob("train/good/*.png")),
            sorted(root.glob("validation/good/*.png")),
            paths,
        )
    ]
    for s, mix in mixtures.items():
        result[s] = compare(
            targets[s].parts,
            mix.crowd.part,
            features,
            s,
            previous[s]["relative_fallback"],
            truth,
        )
    return result

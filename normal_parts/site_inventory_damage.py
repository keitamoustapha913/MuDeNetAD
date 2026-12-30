"""Review broad inventory alarms using a joint presence and damage network."""

import cv2 as cv
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from . import site_contrast_inventory as ci


def corrupt(patches, background):
    n = len(patches)
    axis = torch.linspace(-1, 1, patches.size(-1))
    y, x = torch.meshgrid(axis, axis, indexing="ij")
    a = torch.rand(n, 1, 1) * 2 * torch.pi
    c, s = torch.cos(a), torch.sin(a)
    u, v = x * c + y * s, y * c - x * s
    cut = (u > torch.rand(n, 1, 1) * 0.7 - 0.15) & (
        v.abs() < torch.rand(n, 1, 1) * 0.7 + 0.25
    )
    cut = cut[:, None] & (torch.rand(n, 1, 1, 1) < 0.5)
    mixed = torch.where(cut, background, patches)
    return mixed, cut.float()


def fit_damage(x, k, seed, steps=350, partial=True):
    torch.manual_seed(seed)
    net = nn.Sequential(
        nn.Conv2d(1, 12, 5, 2, 2),
        nn.SiLU(),
        nn.Conv2d(12, 24, 3, 2, 1),
        nn.SiLU(),
        nn.Conv2d(24, 32, 3, 2, 1),
        nn.SiLU(),
        nn.Flatten(),
        nn.Linear(288, 64),
        nn.SiLU(),
        nn.Linear(64, 145),
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.003)
    data = torch.from_numpy(x)
    for it in range(steps):
        ids = torch.randint(len(x), (16,))
        batch = data[ids].flatten(0, 1).unsqueeze(1)
        batch = ci.mobile.sets.views(batch)
        labels = (torch.arange(x.shape[1]) < k).float().repeat(len(ids))
        neg = batch[labels == 0]
        mixed, cut = corrupt(batch, neg[torch.randint(len(neg), (len(batch),))])
        logits = net(ci.mobile.sets.normalize(mixed if partial else batch))
        target = F.avg_pool2d(cut, 2).flatten(1) * labels[:, None]
        loss = F.binary_cross_entropy_with_logits(logits[:, 0], labels)
        if partial:
            loss += F.binary_cross_entropy_with_logits(
                logits[:, 1:], target, pos_weight=torch.tensor(5.0)
            )
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval()


@torch.no_grad()
def damage_scores(net, patches):
    data = torch.from_numpy(patches).flatten(0, 1).unsqueeze(1)
    out = torch.cat(
        [net(ci.mobile.sets.normalize(b)) for b in data.split(256)]
    ).reshape(*patches.shape[:2], -1)
    return out[:, :, 0].numpy(), out[:, :, 1:].sigmoid().reshape(
        *patches.shape[:2], 12, 12
    ).numpy()


def fit_types(x, k, classifier, expected, seed, partial=True, steps=300):
    data = torch.from_numpy(x[:, :k])
    with torch.no_grad():
        labels = classifier(torch.from_numpy(ci.features(x[:, :k], 3))).squeeze(-1) > 0
    reliable = labels.sum(1) == expected
    data = data[reliable].flatten(0, 1).unsqueeze(1)
    target = labels[reliable].flatten().float()
    bg = torch.from_numpy(x[:, k:]).flatten(0, 1).unsqueeze(1)
    torch.manual_seed(seed)
    net = nn.Sequential(
        nn.Conv2d(1, 12, 5, 2, 2),
        nn.SiLU(),
        nn.Conv2d(12, 24, 3, 2, 1),
        nn.SiLU(),
        nn.Conv2d(24, 32, 3, 2, 1),
        nn.SiLU(),
        nn.Flatten(),
        nn.Linear(288, 64),
        nn.SiLU(),
        nn.Linear(64, 1),
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.003)
    for it in range(steps):
        ids = torch.randint(len(data), (96,))
        batch = ci.mobile.sets.views(data[ids])
        mixed, _ = corrupt(batch, bg[torch.randint(len(bg), (len(batch),))])
        logits = net(ci.mobile.sets.normalize(mixed if partial else batch))
        loss = F.binary_cross_entropy_with_logits(logits.flatten(), target[ids])
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval()


@torch.no_grad()
def types(net, z):
    data = torch.from_numpy(z).flatten(0, 1).unsqueeze(1)
    return (
        torch.cat([net(ci.mobile.sets.normalize(b)) for b in data.split(256)])
        .reshape(*z.shape[:2])
        .numpy()
    )


def project(shape, row, side, field):
    # Half-resolution correlation peaks use pixel centers at 2*x + 0.5.
    _, x, y = row
    left, top = round(x - 0.5) - side + 1, round(y - 0.5) - side + 1
    mask = np.zeros(shape, bool)
    mask[top : top + 2 * side, left : left + 2 * side] = (
        cv.resize(field, (2 * side, 2 * side)) > 0.5
    )
    return mask


def revised(prev, broad, rows, scores, maps, raw, control, k, side, kinds, expected):
    if not broad:
        return [prev] * 7

    def locate(values, local, types=None, severe=False):
        active = values > 0
        if active.sum() != k:
            return prev
        if types is None:
            if (raw > 0).sum() >= k:
                return prev
            idx = np.where(active & (raw <= 0))[0]
            j = idx[values[idx].argmax()]
        else:
            damage = maps.mean((1, 2)) * active
            j = damage.argmax()
            if (types[active] > 0).sum() != expected and not (
                severe and damage[j] > 1 / 3
            ):
                return prev
        return project(
            prev.shape, rows[j], side, maps[j] if local else np.ones_like(maps[j])
        )

    return [
        prev,
        locate(control, False),
        locate(scores, False),
        locate(scores, True),
        locate(scores, True, kinds[0]),
        locate(scores, True, kinds[1]),
        locate(scores, True, kinds[1], True),
    ]


def cutoff(valid, k):
    """Estimate the upper tail of the first unexpected match on healthy photos."""
    return np.quantile((-np.sort(-valid, axis=1))[:, k], 0.95)


def review(seed, model, evidence):
    x, v, z, rows, raw, classifier, expected = evidence
    template, k, *_ = model
    with torch.random.fork_rng(devices=[]):
        controls = fit_damage(x, k, seed, partial=False)
        valid, _ = damage_scores(controls, v)
        control = damage_scores(controls, z)[0] - cutoff(valid, k)
        net = fit_damage(x, k, seed)
        valid, _ = damage_scores(net, v)
        scores, maps = damage_scores(net, z)
        cut = cutoff(valid, k)
        scores = scores - cut
        kinds = []
        for partial in (False, True):
            identity = fit_types(x, k, classifier, expected, seed, partial)
            kinds.append(types(identity, z))
            print(
                "validation",
                seed,
                partial,
                ((valid > cut).sum(1) == k).sum(),
                ((types(identity, v)[:, :k] > 0).sum(1) == expected).sum(),
                flush=True,
            )

    def predict(i, prev, broad):
        return revised(
            prev,
            broad,
            rows[i],
            scores[i],
            maps[i],
            raw[i],
            control[i],
            k,
            len(template),
            [labels[i] for labels in kinds],
            expected,
        )

    return predict


def coverage_limit(rows, categories):
    """Oracle bound when empty predictions must stay empty, even on damaged photos."""
    physical = rows[np.asarray(categories) == "structural_anomalies", -1]
    empty = physical[:, 0] == 0
    missed = int(physical[empty, 1].sum())
    total = int(physical[:, 1].sum())
    if not total:
        raise ValueError("No annotated structural pixels")
    return int(empty.sum()), missed, 200 * (total - missed) / (2 * total - missed)

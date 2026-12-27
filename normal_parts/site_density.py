"""Estimate which learned regions have lost their typical local appearance."""

import cv2 as cv
import numpy as np
import torch
from torch import nn

from .site_mix import learn
from .site_presence import intersect


def regions(train):
    return intersect(learn(train, 42), learn(train, 7))


def fit(train, masks, seed, steps=400):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        x = torch.from_numpy(train).flatten(1, 2)
        center = x.mean((0, 1))
        scale = x.std((0, 1)).clamp_min(1.0)
        index = np.zeros(train.shape[1:3], dtype=np.int64)
        for i, m in enumerate(masks, 1):
            index[m] = i
        y = torch.from_numpy(index.flatten())
        net = nn.Sequential(
            nn.Linear(x.size(-1), 48),
            nn.SiLU(),
            nn.Linear(48, 48),
            nn.SiLU(),
            nn.Linear(48, len(masks) + 1),
        )
        opt = torch.optim.AdamW(net.parameters(), lr=0.006)
        for _ in range(steps):
            i = torch.randint(len(x), (1024,))
            j = torch.randint(len(y), (1024,))
            loss = nn.functional.cross_entropy(net((x[i, j] - center) / scale), y[j])
            opt.zero_grad()
            loss.backward()
            opt.step()
    return net.eval(), center, scale


@torch.no_grad()
def membership(model, photos, masks):
    net, center, scale = model
    rows = []
    for batch in torch.from_numpy(photos).split(16):
        p = net((batch - center) / scale).softmax(-1).numpy()
        rows.append(np.stack([p[:, m, i].mean(1) for i, m in enumerate(masks, 1)], 1))
    return np.vstack(rows)


def deficits(normal, observed):
    typical = np.median(normal, 0)
    return (typical - observed) / (typical - normal.min(0)).clip(0.01)


def fields(masks, scores, ratio):
    expanded = np.stack(
        [cv.dilate(m.astype("uint8"), np.ones((3, 3), "uint8")) for m in masks]
    )
    peak = scores.max(1, keepdims=True)
    chosen = scores >= ratio * peak
    return (
        ((chosen.astype("f") @ expanded.reshape(len(masks), -1)) > 0)
        .reshape(-1, *masks[0].shape)
        .astype("f")
    )


@torch.no_grad()
def proposals(model, query, masks, n):
    net, center, scale = model
    raw = membership(model, query, masks)
    values = deficits(raw[:n], raw[n:])
    typical = np.median(raw[:n], axis=0)
    fraction = 1 - raw[n:] / typical.clip(0.01)
    active = (values > 3) & (fraction > 0.15)
    outlines = np.zeros((len(values), *masks[0].shape), "f")
    local = outlines.copy()
    selected = np.flatnonzero(active.any(1))
    if len(selected):
        probabilities = (
            net((torch.from_numpy(query[n:][selected]) - center) / scale)
            .softmax(-1)
            .numpy()
        )
        for idx, p in zip(selected, probabilities, strict=True):
            for j in np.flatnonzero(active[idx]):
                mask = masks[j]
                outlines[idx][mask] = 1
                avg = cv.blur(p[..., j + 1] * mask, (5, 5)) / cv.blur(
                    mask.astype("f"), (5, 5)
                ).clip(0.01)
                local[idx][mask & (avg < typical[j] * 0.5)] = 1
    kernel = np.ones((3, 3), "uint8")

    def grow(ms):
        return np.stack([cv.dilate(m, kernel) for m in ms])

    return values, active, grow(outlines), grow(local)


def broad(first, second, active):
    """Cover entire regions when multiple areas change or the deficit is large."""
    return (np.minimum(first, second).max(1) > 10) | (np.asarray(active).sum(1) > 1)


def inspect(train, validation, photos, prior, seed, method="adaptive"):
    from .discovery import appearance_modes
    from .site_hide import describe as thumbnail

    train = list(train)
    if (
        method == "adaptive"
        and len(np.unique(appearance_modes(np.stack([thumbnail(im) for im in train]))))
        > 1
    ):
        return list(prior)
    from .site_mix import describe

    train = np.stack([describe(im) for im in train])
    masks = regions(train)
    if len(masks) < 2:
        return list(prior)
    query = np.stack([describe(im) for batch in (validation, photos) for im in batch])
    decisions = []
    scores = []
    for start in (42, 7):
        model = fit(train, masks, start)
        values, selected, full, local = proposals(model, query, masks, len(validation))
        decisions.append(selected)
        scores.append(values.astype(float).round(5))
        if int(seed) == start:
            options = {"full": full, "local": local}
            active = selected
    if int(seed) not in (42, 7):
        raise ValueError("Expected start 42 or 7")
    if method == "adaptive":
        big = broad(*scores, active)
        fields_for_seed = np.where(
            big[:, None, None], options["full"], options["local"]
        )
    else:
        fields_for_seed = options[method]
    both = (decisions[0] & decisions[1]).any(1)
    result = []
    for old, flag, field in zip(prior, both, fields_for_seed, strict=True):
        if not flag or not field.any():
            result.append(old)
        else:
            result.append(cv.resize(field, old.shape[::-1]) > 0.5)
    return result

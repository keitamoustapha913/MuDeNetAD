"""Measure sensitivity of one-to-one inventory scores to color and brightness."""

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

from .bag_decoder import replace
from .bag_flow import Inventory, signature


def adjust(x, mode):
    if mode == "raw":
        return x
    if mode == "gray":
        return np.stack((x[..., :3].mean(-1), x[..., 3:].mean(-1)), -1)
    if mode == "balance":
        gain = x[..., :3].mean((1, 2), keepdims=True).clip(1)
        return x * (100 / np.concatenate((gain, gain), -1))
    if mode == "center":
        return x - x.mean((1, 2), keepdims=True)
    raise ValueError(mode)


def principal(ref, query, fraction):
    """Keep enough directions to explain the selected normal variance."""
    if not 0 < fraction <= 1:
        raise ValueError("Invalid explained variance")
    center = ref.mean((0, 1, 2))
    eig, axes = np.linalg.eigh(np.cov((ref - center).reshape(-1, len(center)).T))
    cumulative = np.maximum(eig[::-1], 0).cumsum()
    k = 1 + int(np.searchsorted(cumulative, cumulative[-1] * fraction))
    projection = axes[:, -k:].astype("f")
    return (ref - center) @ projection, (query - center) @ projection


def match(ref, query, mode):
    if mode.startswith("pca"):
        train, values = principal(ref, query, float(mode[3:]) / 100)
    else:
        train = adjust(ref, mode)
        values = adjust(query, mode)
    model = Inventory.fit(train)
    n, h, w, c = values.shape
    x = (values.reshape(n, h * w, c) - model.center) @ model.transform
    near = cdist(signature(x), model.signatures, "sqeuclidean").argmin(1)
    costs = []
    fixed = []
    for a, b in zip(x, model.train[near], strict=True):
        cost = cdist(a, b, "sqeuclidean") / c
        i, j = linear_sum_assignment(cost)
        costs.append(cost[i, j].mean())
        fixed.append(cost.diagonal().copy())
    return np.array(costs), np.stack(fixed).reshape(n, h, w)


def prepare(train, query):
    controls, targets = train[-160:-96], train[-96:]
    changed, mask = replace(targets, 42)
    inputs = np.concatenate([controls, changed, query])
    energy, raw = match(train[:-160], inputs, "raw")
    raw = torch.from_numpy(raw[:, None].astype("f"))
    x = torch.log1p(raw / raw[: len(controls)].mean(0).clamp_min(0.0001))
    scores = {"raw": energy[160:]}
    for mode in ("center", "balance", "gray", "pca95", "pca99"):
        scores[mode] = match(train[:-160], query, mode)[0]
    return (x[len(controls) : 160], mask), x[160:], scores

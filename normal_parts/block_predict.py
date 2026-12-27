"""Predict entire groups of cells from the other groups in a normal photograph."""

import numpy as np
import torch
from scipy.cluster.hierarchy import cut_tree, linkage
from scipy.spatial.distance import squareform

from .bag_decoder import replace
from .bag_shift import match


def groups(x, count=16, balanced=False):
    """Cluster cells whose measurements vary together, including inverse links."""
    n, m, c = x.shape
    if not 1 <= count <= m:
        raise ValueError("Invalid group count")
    # Frobenius inner products of the centered linear kernels of each cell.
    z = x.transpose(1, 2, 0).copy().reshape(m * c, n)
    cov = (z @ z.T).reshape(m, c, m, c)
    gram = (cov**2).sum((1, 3))
    norm = np.sqrt(gram.diagonal()).clip(1e-8)
    dist = 1 - (gram / norm[:, None] / norm[None]).clip(0, 1)
    np.fill_diagonal(dist, 0)
    if balanced:
        return bisect(1 - dist, count)
    return cut_tree(
        linkage(squareform(dist, checks=False), method="average"), n_clusters=count
    ).ravel()


def bisect(similarity, count):
    """Split each group by the median projection on its principal centered axis."""
    blocks = [np.arange(len(similarity))]
    if count < 1 or count & (count - 1) or len(similarity) % count:
        raise ValueError("Need equally sized groups and a power of two")
    while len(blocks) < count:
        children = []
        for idx in blocks:
            k = similarity[np.ix_(idx, idx)]
            k = k - k.mean(0) - k.mean(1, keepdims=True) + k.mean()
            axis = np.linalg.eigh(k)[1][:, -1]
            axis *= np.sign(axis[np.abs(axis).argmax()])
            children.extend(np.split(idx[np.argsort(axis, kind="stable")], 2))
        blocks = children
    labels = np.empty(len(similarity), int)
    for i, idx in enumerate(blocks):
        labels[idx] = i
    return labels


def predict(ref, query, labels):
    """Dual ridge regression excluding the entire target group from the inputs."""
    n, m, c = ref.shape
    if labels.shape != (m,):
        raise ValueError("One label per cell required")
    result = np.empty_like(query)
    r = ref.reshape(n, -1)
    q = query.reshape(len(query), -1)
    gram = r @ r.T
    cross = q @ r.T
    for label in np.unique(labels):
        keep = labels == label
        target = ref[:, keep].reshape(n, -1)
        visible = gram - target @ target.T
        rhs = cross - query[:, keep].reshape(len(query), -1) @ target.T
        ridge = max(1.0, np.trace(visible) / n * 0.1)
        estimate = rhs @ np.linalg.solve(visible + ridge * np.eye(n), target)
        result[:, keep] = estimate.reshape(len(query), -1, c)
    return result


def signals(bank, inputs, balanced=False):
    n, h, w, c = bank.shape
    flat = bank.astype(float).reshape(n, h * w, c)
    center = flat.mean(0)
    norm = flat.std(0).clip(3)
    ref = (flat - center) / norm
    z = (inputs.reshape(len(inputs), h * w, c) - center) / norm
    y, x = np.indices((h, w))
    tile = ((y // 4) * ((w + 3) // 4) + x // 4).ravel()
    learned = groups(ref, len(np.unique(tile)), balanced)
    random = np.random.default_rng(42).permutation(learned)
    maps = []
    for labels in (None, tile, random, learned):
        err = z if labels is None else z - predict(ref, z, labels)
        controls = err[:64].transpose(1, 0, 2)
        cov = controls.transpose(0, 2, 1) @ controls / len(err[:64])
        inverse = np.linalg.inv(cov + 0.03 * np.eye(c))
        maps.append(np.einsum("nmc,mcd,nmd->nm", err, inverse, err) / c)
    raw = np.stack(maps, axis=1).reshape(len(inputs), 4, h, w)
    return torch.from_numpy(np.log1p(raw).astype("f")), learned


def prepare(train, query, balanced=False):
    changed, mask = replace(train[-96:], 42)
    inputs = np.concatenate([train[-160:-96], changed, query])
    z, labels = signals(train[:-160], inputs, balanced)
    print("Group sizes", np.bincount(labels), flush=True)
    energy = match(train[:-160], query, "center")[0]
    return (z[64:160], mask), z[160:], energy

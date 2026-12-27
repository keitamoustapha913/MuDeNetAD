"""Estimate how much each single-cell replacement repairs an inventory."""

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import NegativeCycleError, floyd_warshall
from scipy.spatial.distance import cdist

from .bag_decoder import replace
from .bag_flow import Inventory, signature
from .bag_shift import match


def repair(cost, replacement):
    """Return original costs and total cost reductions after individual row changes."""
    if (
        cost.ndim != 2
        or cost.shape[0] != cost.shape[1]
        or replacement.shape != cost.shape
    ):
        raise ValueError("Expected paired square cost matrices")
    rows, cols = linear_sum_assignment(cost)
    original = cost[rows, cols]
    # Edge j -> k lets row j take the column currently assigned to row k.
    # A shortest path back to i completes a cycle after changing row i.
    delta = np.ascontiguousarray(cost[:, cols] - original[:, None], dtype=np.float64)
    # Explicit CSR entries preserve zero-cost ties and very small differences.
    n = len(cost)
    edges = csr_matrix(
        (delta.ravel(), np.tile(np.arange(n), n), np.arange(n + 1) * n), shape=(n, n)
    )
    try:
        paths = floyd_warshall(edges)
    except NegativeCycleError:
        # Reweight zero-cost cycles to prevent floating-point roundoff
        # from accumulating on equivalent assignments.
        potential = np.zeros(n)
        for _ in range(n):
            new = np.minimum(potential, (potential[:, None] + delta).min(0))
            if np.array_equal(new, potential):
                break
            potential = new
        offset = potential[:, None] - potential
        reduced = delta + offset
        tolerance = 64 * n * np.finfo(float).eps * max(1.0, abs(delta).max())
        if reduced.min() < -tolerance:
            raise
        edges.data[:] = np.maximum(0.0, reduced).ravel()
        paths = floyd_warshall(edges) - offset
    revised = (replacement[:, cols] + paths.T).min(1)
    return original, original - revised


def evidence(ref, query):
    model = Inventory.fit(ref)
    n, h, w, c = query.shape
    x = (query.reshape(n, h * w, c) - model.center) @ model.transform
    near = cdist(signature(x), model.signatures, "sqeuclidean").argmin(1)
    fields = []
    for a, j in zip(x, near, strict=True):
        b = model.train[j]
        cost = cdist(a, b, "sqeuclidean") / c
        matched, gain = repair(cost, cdist(b, b, "sqeuclidean") / c)
        fields.append(
            np.stack([cost.diagonal(), matched, gain.clip(0), (-gain).clip(0)])
        )
    return torch.from_numpy(np.stack(fields).reshape(n, 4, h, w)).float()


def prepare(train, query):
    controls, targets = train[-160:-96], train[-96:]
    changed, mask = replace(targets, 42)
    raw = evidence(train[:-160], np.concatenate([controls, changed, query]))
    base = raw[:64].mean(0).clamp_min(0.0001)
    x = torch.log1p(raw / base)
    energy = match(train[:-160], query, "center")[0]
    return (x[64:160], mask), x[160:], energy

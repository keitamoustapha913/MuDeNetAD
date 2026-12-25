"""Compare a direct context predictor with one allowing unrelated observations."""

import numpy as np
import torch
from scipy.special import logsumexp, roots_legendre

from .landmark_pair import ViewNet


def evidence(logp, classes):
    """Log likelihood ratio of direct prediction to random replacement.

    Each observation is replaced by a uniform class with probability r.
    Integrate over r in [0, 1] with a uniform prior. The product is a degree
    n polynomial, so ceil((n+1)/2) Gauss-Legendre nodes suffice.
    """
    logp = np.asarray(logp, dtype=float)
    if (
        logp.ndim != 1
        or not logp.size
        or not np.isfinite(logp).all()
        or (logp > 0).any()
        or classes < 2
    ):
        raise ValueError("Expected finite log probabilities and multiple classes")
    if np.all(logp == -np.log(classes)):
        return 0.0
    x, weights = roots_legendre(len(logp) // 2 + 1)
    rate = (1 + x[:, None]) / 2
    mixture = np.logaddexp(np.log1p(-rate) + logp, np.log(rate / classes))
    return float(logp.sum() - logsumexp(mixture.sum(1), b=weights / 2))


@torch.no_grad()
def likelihood(net, values, labels):
    x = torch.tensor((values - net.mean) / net.scale, dtype=torch.float32)
    return net.net(x).log_softmax(-1)[torch.arange(len(x)), labels].numpy()


def held_out(values, labels, seed, folds=5):
    """Exclude each image from its own patch classifier fit."""
    if folds < 2 or len(labels) < folds or np.min(np.bincount(labels)) < 2:
        raise ValueError("Insufficient examples to hold out every class")
    rng = np.random.default_rng(seed)
    indices = np.concatenate(
        [rng.permutation(np.flatnonzero(labels == c)) for c in np.unique(labels)]
    )
    scores = np.empty(len(labels))
    with torch.random.fork_rng(devices=[]):
        for i in range(folds):
            test = indices[i::folds]
            train = np.setdiff1d(indices, test)
            net = ViewNet.fit(values[train], labels[train], seed)
            scores[test] = likelihood(net, values[test], labels[test])
    return scores

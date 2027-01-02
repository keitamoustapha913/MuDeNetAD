"""Measure how much local color is recoverable from the surface network."""

import numpy as np

from .data import read
from .shared_dense_covariance import codes
from .shared_dense_neighbors import pool, report
from .shared_dense_scale import main, test_examples


def fit(pairs):
    """Fit a regularized linear readout of patch color using healthy patches."""
    x, y = zip(
        *((b.reshape(-1, b.shape[-1]), a.reshape(-1, 3)) for a, b in pairs), strict=True
    )
    x, y = np.concatenate(x).astype(float), np.concatenate(y).astype(float)
    center = x.mean(0)
    bias = y.mean(0)
    x -= center
    gram = x.T @ x
    ridge = 1e-5 * gram.trace() / len(gram) + 1e-8
    weight = np.linalg.solve(gram + ridge * np.eye(len(gram)), x.T @ (y - bias))
    return weight.astype("f"), (bias - center @ weight).astype("f")


def evaluate(root, net, seed, train):
    valid = [read(p) for p in sorted(root.glob("validation/good/*.png"))]
    test, truth = test_examples(root)

    def pair(im):
        return tuple(pool(x) for x in codes(net, im))

    pairs = [pair(im) for im in train]
    weight, bias = fit(pairs)
    features = [b @ weight + bias for a, b in pairs]
    error = []
    for im in valid + test:
        a, b = pair(im)
        features.append(b @ weight + bias)
        if len(error) < len(valid):
            error.append(np.mean((features[-1] - a) ** 2))
    yield f"{root.name} {seed} validation_rmse {127.5 * np.sqrt(np.mean(error)):.3f}"
    yield from report(
        root.name, seed, "readout", features, len(train), len(valid), truth
    )


if __name__ == "__main__":
    main(evaluate)

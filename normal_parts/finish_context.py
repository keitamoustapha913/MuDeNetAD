"""Standardize surface detail against normal examples of similar color."""

import numpy as np
from scipy.ndimage import gaussian_filter


def index(features):
    return tuple(
        np.clip((features[..., i] + 1) * 16, 0, 31).astype(np.int32) for i in range(3)
    )


def profile(bank):
    """Estimate the mean log texture at each color, with a global fallback."""
    cells = index(bank)
    weight = np.zeros((32,) * 3)
    np.add.at(weight, cells, 1)
    count = gaussian_filter(weight, 1)
    values = []
    for band in bank[:, 3:].T:
        total = np.zeros_like(weight)
        np.add.at(total, cells, band)
        values.append((gaussian_filter(total, 1) + band.mean()) / (count + 1))
    return np.stack(values, axis=-1).astype("f")


def relative(features, table):
    z = features.copy()
    z[..., 3:] -= table[index(features)]
    return z


def moments(bank):
    """Replace product colors with the local covariance of the two detail bands."""
    mu = profile(bank)
    second = bank.copy()
    second[:, 3:] **= 2
    var = np.maximum(profile(second) - mu**2, 1e-6)
    second[:, 3] = bank[:, 3] * bank[:, 4]
    cov = profile(second)[..., 0] - mu[..., 0] * mu[..., 1]
    sigma = np.sqrt(var)
    corr = (cov / (sigma[..., 0] * sigma[..., 1])).clip(-1, 1)
    return np.concatenate((sigma, corr[..., None], mu), axis=-1)


def condition(features, table):
    if table.shape[-1] == 2:
        return relative(features, table)
    z = table[index(features)]
    z[..., 3:] = features[..., 3:] - z[..., 3:]
    return z

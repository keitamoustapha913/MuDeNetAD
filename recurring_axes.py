"""Discover equally spaced partitions from normal views without a fixed pixel pitch."""

import itertools
import math

import numpy as np
import torch
from scipy.signal import find_peaks
from torch import nn


def periodic_peaks(profile):
    """Compare nested peak sets with uniform interiors given their endpoints."""
    peaks, props = find_peaks(profile, prominence=0)
    order = peaks[np.argsort(-props["prominences"])]
    best = None
    limit = math.log(0.05 / max(len(order) - 3, 1))
    for n in range(4, len(order) + 1):
        chosen = np.sort(order[:n])
        span = int(chosen[-1] - chosen[0])
        ideal = np.linspace(*chosen[[0, -1]], n)
        error = np.abs(chosen - ideal).max()
        # Round the comparison interval outward to allow for pixel quantization.
        width = (2 * error + 1) / span
        if width >= 1 / (n - 1):
            continue
        score = math.lgamma(n - 1) + (n - 2) * math.log(width)
        if score < limit:
            limit, best = score, chosen
    return best


def features(views):
    # Per-view normalization leaves the order of intensities intact.
    x = torch.from_numpy(np.ascontiguousarray(views)).float()
    x = (x - x.mean((1, 2), keepdim=True)) / x.std((1, 2), keepdim=True).clamp_min(1e-6)
    return (
        torch.nn.functional.pad(x.permute(0, 3, 1, 2), (2, 2, 0, 0), mode="replicate")
        .unfold(3, 5, 1)
        .permute(0, 2, 3, 1, 4)
    )


@torch.random.fork_rng(devices=[])
def fit_axis(views, seed, *, robust=False, selector=periodic_peaks):
    """Predict another scan line's brightness at the same coordinate."""
    torch.manual_seed(seed)
    x = features(views)
    count, height, width = x.shape[:3]
    target = x[..., 2].amin(-1).mean((0, 1))
    net = nn.Sequential(nn.Linear(15, 24), nn.SiLU(), nn.Linear(24, 1))
    opt = torch.optim.Adam(net.parameters(), lr=0.01)
    for _ in range(120):
        cols = torch.randint(width, (1024,))
        sample = x[
            torch.randint(count, cols.shape), torch.randint(height, cols.shape), cols
        ]
        loss = (net(sample.flatten(1)).flatten() - target[cols]).square().mean()
        opt.zero_grad()
        loss.backward()
        opt.step()

    def estimate(images):
        with torch.no_grad():
            data = features(images)
            responses = net(data.flatten(-2)).squeeze(-1)
            if robust:
                # A line should persist across scan lines, even in the lower tail.
                response = responses.mean(0).quantile(0.25, dim=0).numpy()
            else:
                response = responses.mean((0, 1)).numpy()
            return selector(response)

    return estimate


def refine(profile, axis):
    # Stay inside the interval assigned to this boundary by its two neighbors.
    breaks = (axis[1:] + axis[:-1]) // 2 + 1
    bounds = np.r_[0, breaks, len(profile)]
    return np.array(
        [lo + np.argmax(profile[lo:hi]) for lo, hi in itertools.pairwise(bounds)]
    )


def discover(train, valid, seed, *, robust=False, clutter=False):
    """Fit on healthy training data, validate separately and refine centers on the training mean."""

    def sample(images):
        return images[np.linspace(0, len(images) - 1, min(len(images), 16), dtype=int)]

    if not len(train) or not len(valid) or train.shape[1:] != valid.shape[1:]:
        raise ValueError("Expected matching, nonempty training and validation images")
    selector, locate = periodic_peaks, refine
    if clutter:
        from axis_clutter import confirm, patch_consensus, refine_local

        selector, locate, robust = patch_consensus, refine_local, True
    mean = train.mean(0).min(2)
    train, valid = sample(train), sample(valid)
    axes = []
    for i in [0, 1]:
        a, b = (
            (train, valid) if i == 0 else (train.swapaxes(1, 2), valid.swapaxes(1, 2))
        )
        predict = fit_axis(a, seed, robust=robust, selector=selector)
        axis = predict(a)
        check = predict(b)
        if clutter:
            axis = confirm(axis, np.quantile(a.mean(0).min(2), 0.25, axis=0))
            check = confirm(check, np.quantile(b.mean(0).min(2), 0.25, axis=0))
        if (
            axis is None
            or check is None
            or len(axis) != len(check)
            or np.any(abs(axis - check) > np.diff(axis).min() / 2)
        ):
            return None
        centers = locate(
            np.quantile(mean, 0.25, axis=i) if robust else mean.mean(i), axis
        )
        if np.any(np.abs(centers - axis) >= np.diff(axis).min() / 2):
            return None
        axes.append(centers)
    return axes

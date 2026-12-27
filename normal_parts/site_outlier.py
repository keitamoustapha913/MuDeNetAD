"""Estimate local patch support separately in each discovered region."""

import cv2 as cv
import numpy as np
import torch

from .site_density import regions


def support(train, q, mask, seed):
    rng = np.random.default_rng(seed)
    bank = train[:, mask].reshape(-1, train.shape[-1])
    center = bank.mean(0)
    scale = bank.std(0).clip(1)
    x = (bank - center) / scale
    w, v = np.linalg.eigh(np.cov(x.T))
    transform = (v / np.sqrt(w + 0.02)).astype("f")
    ref = torch.from_numpy(
        x[rng.choice(len(x), min(len(x), 2048), replace=False)] @ transform
    )
    z = torch.from_numpy(((q[:, mask] - center) / scale) @ transform).flatten(0, 1)
    return (
        torch.cat([torch.cdist(b, ref).amin(1) for b in z.split(1024)])
        .numpy()
        .reshape(len(q), -1)
    )


def measure(train, q, n, seed, masks):
    if not 0 < n <= len(q):
        raise ValueError("Need normal calibration photos")
    result = np.zeros(q.shape[:3], "f")
    for mask in masks:
        d = support(train, q, mask, seed)
        normal = d[:n]
        base = np.median(normal, 0)
        dev = np.percentile(normal, 95, axis=0) - base
        result[:, mask] = ((d - base) / dev.clip(0.5)).clip(0)
    sm = np.stack([cv.GaussianBlur(row, (5, 5), 0.85) for row in result])
    return sm[n:] / sm[:n].max().clip(0.001)


def select(peak, spread, prior, area, imbalance, transfer, method="guarded"):
    if method not in ("blank", "replace", "compact", "guarded"):
        raise ValueError("Unknown selection method")
    if not prior:
        return peak > 1.1
    if method == "blank" or peak <= 1:
        return False
    if method == "replace":
        return True
    if spread * 3 >= prior:
        return False
    if method == "compact":
        return True
    return prior * 8 > area and not imbalance and not transfer


def guards(records, flows, peaks):
    from .site_balance import choose

    active = choose(records, ("42", "7"), 0, 2, np.asarray(peaks), motion=True) >= 0
    x = np.minimum(flows["42"], flows["7"])
    transfer = (x > 3) & ~np.eye(x.shape[-1], dtype=bool)
    return active, transfer.any((1, 2))


def inspect(train, val, photos, prior, seed):
    from .discovery import appearance_modes
    from .site_balance import evidence
    from .site_density import fit
    from .site_exchange import flows, shifts
    from .site_hide import describe as thumbnail
    from .site_mix import describe
    from .site_route import discover_route

    if (
        discover_route(train, val)[0] != "spatial"
        or len(np.unique(appearance_modes(np.stack([thumbnail(im) for im in train]))))
        != 1
    ):
        yield from prior
        return
    x = np.stack([describe(im) for im in train])
    masks = regions(x)
    if len(masks) < 2:
        yield from prior
        return
    q = np.stack([describe(im) for batch in (val, photos) for im in batch])
    n = len(val)
    f = measure(x, q, n, int(seed), masks)
    peaks = f.max((1, 2)).astype(float).round(5)
    scores = {
        str(s): shifts(flows(fit(x, masks, s), q, masks), n).astype(float).round(4)
        for s in (42, 7)
    }
    active, transfer = guards(evidence(x, q, masks, n), scores, peaks)
    for field, peak, a, b, old in zip(f, peaks, active, transfer, prior, strict=True):
        region = cv.resize(field, old.shape[::-1])
        spread = int((region > 0.2 * field.max()).sum())
        if select(peak, spread, int(old.sum()), old.size, a, b):
            yield region > 0.4 * field.max()
        else:
            yield old

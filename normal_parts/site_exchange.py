"""Measure reciprocal movement of learned appearances between regions."""

import cv2 as cv
import numpy as np
import torch

from .site_density import fit, regions


@torch.no_grad()
def flows(model, query, masks):
    net, center, scale = model
    rows = []
    for batch in torch.from_numpy(query).split(12):
        p = net((batch - center) / scale).softmax(-1).numpy()[..., 1:]
        rows.append(np.stack([p[:, mask].mean(1) for mask in masks], 1))
    return np.concatenate(rows)


def shifts(p, n):
    base = np.median(p[:n], axis=0)
    return (p[n:] - base) / (p[:n].max(0) - base).clip(0.01)


def measure(train, q, n):
    masks = regions(train)
    if len(masks) < 2:
        return [], {}
    values = {}
    for s in (42, 7):
        model = fit(train, masks, s)
        p = flows(model, q, masks)
        values[str(s)] = shifts(p, n).astype(float).round(4)
    return masks, values


def outline(masks, i, j):
    return cv.dilate((masks[i] | masks[j]).astype("f"), np.ones((3, 3), "uint8"))


def pair(scores, method="reciprocal"):
    x = np.asarray(scores)
    if (
        x.ndim != 3
        or x.shape[0] != 2
        or x.shape[1] != x.shape[2]
        or not np.isfinite(x).all()
    ):
        raise ValueError("Expected two finite square matrices")
    joint = x.min(0)
    weak = np.minimum(joint, joint.T)
    strong = np.maximum(joint, joint.T)
    if method == "one_way":
        ok = strong > 3
    elif method == "both":
        ok = weak > 1
    elif method == "reciprocal":
        ok = (weak > 1) & (strong > 3)
    else:
        raise ValueError("Unknown exchange test")
    i, j = np.where(np.tril(ok, -1))
    if not len(i):
        return None
    k = strong[i, j].argmax()
    return int(i[k]), int(j[k])


def inspect(train, val, photos, prior):
    from .discovery import appearance_modes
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
    photos = list(photos)
    x = np.stack([describe(im) for im in train])
    query = np.stack([describe(im) for batch in (val, photos) for im in batch])
    masks, values = measure(x, query, len(val))
    for k, (im, old) in enumerate(zip(photos, prior, strict=True)):
        if im.shape[:2] != old.shape:
            raise ValueError("Different image dimensions")
        choice = pair([a[k] for a in values.values()]) if values else None
        if choice is not None:
            mask = cv.resize(outline(masks, *choice), old.shape[::-1]) > 0.5
            if mask.sum() > old.sum():
                yield mask
                continue
        yield old

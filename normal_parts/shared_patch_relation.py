"""Predict the geometry of a discovered pair from the material between it."""

import sys
from dataclasses import dataclass
from pathlib import Path

import cv2 as cv
import numpy as np
import torch
from torch import nn

from . import shared_patch_body as body


@dataclass
class Pair:
    span: float
    width: np.ndarray
    area: float
    color: np.ndarray
    offset: np.ndarray
    near: np.ndarray
    u: np.ndarray
    v: np.ndarray
    inside: np.ndarray
    colored: np.ndarray
    depth: np.ndarray


def measure(image, row, cut):
    (left, p, _), (right, q, _) = row
    span = np.linalg.norm(q - p)
    if span == 0:
        raise ValueError("Coincident part centers")
    axis = (q - p) / span
    y, x = np.indices(left.shape, dtype="f")
    u = (x - p[0]) * axis[0] + (y - p[1]) * axis[1]
    v = (y - p[1]) * axis[0] - (x - p[0]) * axis[1]
    width = np.array(
        [np.ptp(np.quantile(v[mask], [0.01, 0.99])) for mask in (left, right)]
    )
    depth = np.array(
        [np.ptp(np.quantile(u[mask], [0.01, 0.99])) for mask in (left, right)]
    )
    start, end = depth[0] / 2, span - depth[1] / 2
    inside = (u > start) & (u < end)
    t = (u - start) / max(1, end - start)
    colored = (np.ptp(image, axis=-1) > cut) & inside
    active = colored & (t > 0.1) & (t < 0.9)
    color = np.median(image[active], axis=0) if active.any() else np.zeros(3)
    color = color / max(color.max(), 1)
    offsets = []
    for ids in (active & (t < 0.25), active & (t > 0.75)):
        offsets.append(np.median(v[ids]) if ids.any() else np.nan)
    near = []
    for position in (t, 1 - t):
        ids = colored & (position > 0.04) & (position < 0.10)
        near.append(np.median(v[ids]) if ids.any() else np.nan)
    return Pair(
        span,
        width,
        active.sum() / max(1, 0.8 * (end - start)),
        color,
        np.array(offsets),
        np.array(near),
        u,
        v,
        inside,
        colored,
        depth,
    )


@torch.random.fork_rng(devices=[])
def fit(x, y, seed, shuffle=False):
    torch.manual_seed(seed)
    inputs = torch.as_tensor(x, dtype=torch.float32)
    target = torch.as_tensor(y, dtype=torch.float32)
    scale = target.mean(0).clamp_min(1e-6)
    if shuffle:
        target = target[torch.randperm(len(target))]
    net = nn.Sequential(nn.Linear(3, 24), nn.SiLU(), nn.Linear(24, 2))
    opt = torch.optim.AdamW(net.parameters(), lr=0.015)
    for _ in range(400):
        loss = (net(inputs) - target / scale).square().mean()
        opt.zero_grad()
        loss.backward()
        opt.step()

    def predict(colors):
        with torch.no_grad():
            return (net(torch.as_tensor(colors, dtype=torch.float32)) * scale).numpy()

    return predict


def calibration(colors, targets, nt, seed, shuffle):
    predict = fit(colors[:nt], targets[:nt], seed, shuffle)
    error = np.abs(predict(colors) - targets)
    return predict, np.maximum(error.max(0) * 1.5, targets[:nt].mean(0) * 0.12)


def mismatch(pair, expected, limit):
    mask = pair.colored.copy()
    for pos, width, depth in zip((0, pair.span), pair.width, pair.depth, strict=True):
        if abs(width - expected) <= limit:
            continue
        band = (np.abs(pair.v) < width / 2) ^ (np.abs(pair.v) < expected / 2)
        mask |= band & (np.abs(pair.u - pos) < depth * 0.75)
    return mask


def missing(pair):
    return pair.inside & (np.abs(pair.v) < pair.width.mean() / 2)


def crossing(pair, near=False):
    lo, hi = np.sort(pair.near if near else pair.offset)
    return pair.inside & (pair.v >= lo) & (pair.v <= hi)


def specific(row, prior):
    """Does the existing outline already identify one body of the pair?"""
    return len(row) == 2 and sum(prior[mask].mean() > 0.5 for mask, _, _ in row) == 1


def review(images, rows, nt, seed):
    if any(len(r) != 2 for r in rows):
        raise ValueError("Expected paired healthy references")
    cut = (
        np.median(
            [
                cv.threshold(np.ptp(x, axis=-1), 0, 255, cv.THRESH_OTSU)[0]
                for x in images[:nt]
            ]
        )
        / 2
    )
    pairs = [measure(im, r, cut) for im, r in zip(images, rows, strict=True)]
    spans = np.array([p.span for p in pairs])
    lower = 2 * spans.min() - np.median(spans[:nt])
    colors = np.stack([p.color for p in pairs])
    targets = np.array([[p.width.mean(), p.area] for p in pairs])
    net, limit = calibration(colors, targets, nt, seed, False)
    shuffled, noise = calibration(colors, targets, nt, seed, True)
    difference = np.nanmax([abs(p.offset[1] - p.offset[0]) for p in pairs])
    near_limit = np.nanmax([abs(p.near[1] - p.near[0]) for p in pairs])
    threshold = targets[:, 1].min() / 2

    def inspect(image, row, prior, surface=False):
        masks = dict.fromkeys(
            (
                "prior",
                "spacing",
                "size",
                "amount",
                "aligned",
                "shuffled",
                "local",
                "contact",
                "protected",
                "specific",
                "control",
                "local_contact",
            ),
            prior,
        )
        pair = measure(image, row, cut) if len(row) == 2 else None
        if not row or (pair and pair.span < lower):
            whole = np.ones_like(prior)
            return {
                k: prior if k in ("prior", "local", "local_contact") else whole
                for k in masks
            }
        if pair is None:
            return masks

        def compare(predict, tol, near=False):
            width, area = predict(pair.color)
            size = prior
            if pair.area < threshold:
                return size, missing(pair), missing(pair)
            if np.abs(pair.width - width).max() > tol[0]:
                size = mismatch(pair, width, tol[0])
                return size, size, size
            if pair.area > area + tol[1]:
                return size, pair.colored, pair.colored
            if near:
                if abs(pair.near[1] - pair.near[0]) > near_limit:
                    return size, size, crossing(pair, True)
                return size, size, size
            if abs(pair.offset[1] - pair.offset[0]) > difference:
                return size, size, crossing(pair)
            return size, size, size

        masks["size"], masks["amount"], masks["aligned"] = compare(net, limit)
        masks["shuffled"] = compare(shuffled, noise)[2]
        masks["local"] = masks["aligned"]
        masks["contact"] = compare(net, limit, True)[2]
        masks["local_contact"] = masks["contact"]
        masks["protected"] = prior if surface and not prior.any() else masks["contact"]
        masks["specific"] = prior if specific(row, prior) else masks["protected"]
        masks["control"] = compare(shuffled, noise, True)[2]
        return masks

    return inspect


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    for line in body.run(list(map(Path, sys.argv[1:])), review=review):
        print(line, flush=True)

"""Simulate compact surface damage with shaded dents or transplanted textures."""

import cv2 as cv
import numpy as np
import torch

from normal_parts.site_curved import simulate
from surface_peers import Peers, collect, dataset, learn
from surface_peers_live import PeerReview

MODES = ("curve", "dent", "transfer")


def mark(tile, donor, rng, mode):
    h, w = tile.shape[:2]
    yy, xx = np.mgrid[:h, :w]
    pos = rng.uniform(-0.24, 0.24, 2)
    dx = xx - w * (0.5 + pos[0])
    dy = yy - h * (0.5 + pos[1])
    angle = rng.uniform(0, 2 * np.pi)
    u = dx * np.cos(angle) + dy * np.sin(angle)
    v = dy * np.cos(angle) - dx * np.sin(angle)
    width = min(h, w) * rng.uniform(0.06, 0.17)
    aspect = rng.uniform(0.6, 1.5)
    noise = cv.resize(
        rng.standard_normal((12, 12)).astype("f"), (w, h), interpolation=cv.INTER_CUBIC
    )
    distance = np.hypot(u / aspect, v * aspect) / width + noise * 0.12
    alpha = np.clip((1 - distance) * width + 0.5, 0, 1).astype("f")
    shade = rng.uniform(0.25, 0.65)
    amount = rng.uniform(0.6, 1.0)
    if mode == "dent":
        # Unequal lighting inside the damaged region plus a rough transition.
        gain = 1 - shade * np.clip(1 - distance * 0.7 + 0.45 * v / width, 0, 1)
        damaged = tile * gain[..., None] + noise[..., None] * 8
    elif mode == "transfer":
        # Move a real high-contrast detail from a different healthy photograph.
        gray = cv.cvtColor(donor, cv.COLOR_BGR2GRAY).astype("f")
        contrast = cv.blur(gray, (13, 13)) - cv.blur(gray, (3, 3))
        y, x = np.unravel_index(
            contrast[8:-8, 8:-8].argmax(), contrast[8:-8, 8:-8].shape
        )
        detail = donor.astype("f") - cv.blur(donor.astype("f"), (17, 17))
        shifted = cv.remap(
            detail,
            (u + x + 8).astype("f"),
            (v + y + 8).astype("f"),
            cv.INTER_LINEAR,
            borderMode=cv.BORDER_REFLECT,
        )
        damaged = cv.blur(tile.astype("f"), (5, 5)) * (1 - shade * 0.35) + shifted
    else:
        raise ValueError("Unknown simulation")
    out = tile + (damaged - tile) * (amount * alpha[..., None])
    return np.clip(out, 0, 255).astype("B"), alpha


def examples(tiles, owners, seed, mode):
    original = np.random.default_rng(seed)
    rng = np.random.default_rng(seed + 1000)
    for i, tile in enumerate(tiles):
        changed, label = simulate(tile, original)
        if i % 2 and label.any():
            candidates = np.flatnonzero(owners != owners[i])
            donor = tiles[rng.choice(candidates)]
            changed, label = mark(tile, donor, rng, mode)
        yield changed, label


def training(peers, tiles, owners, seed, mode):
    if mode == "curve":
        return dataset(peers, tiles, owners, seed)
    changed, labels = zip(*examples(tiles, owners, seed, mode), strict=True)
    inputs = torch.cat(list(peers.inputs(np.stack(changed), owners)))
    return inputs, torch.from_numpy(np.stack(labels))[:, None]


def models(support, train, valid, seed, modes):
    owners, _, tiles = collect(train, support)
    _, _, held = collect(valid, support)
    peers = Peers(tiles, owners)
    for mode in modes:
        net = learn(training(peers, tiles, owners, seed, mode), seed, True)
        model = PeerReview(support, peers, net)
        model.calibrate(tiles, owners, held)
        yield model

"""Learn a patch distribution in free space after explaining the normal inventory."""

import json
import lzma
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from .data import load_normals
from .dual_inventory import DualInventory
from .inventory_texture import InventoryTexture
from .patch_balance_results import read
from .patch_density import PatchDensity, features
from .texture_residual import hull
from .warning_cache import score, verified_masks


def visible(texture, image):
    _, coverage = texture.fields(image)
    return texture.interior & ~coverage["combined"]


def groups(field, open_area, level):
    support = open_area & (field > level)
    dilation = cv.dilate(np.uint8(support), np.ones((3, 3), np.uint8))
    _, labels = cv.connectedComponents(dilation)
    mass = np.bincount(labels[support], weights=(field[support] - level).astype(float))
    if not len(mass):
        return 0.0, support
    best = mass.argmax()
    return float(mass[best]), support & (labels == best)


def fit(texture, train, val, seed):
    rng = np.random.default_rng(seed)
    samples = []
    for im in train:
        free = visible(texture, im)[::4, ::4]
        z = features(im)[free]
        if len(z):
            samples.append(z[rng.integers(len(z), size=512)])
    net = PatchDensity.fit_samples(np.concatenate(samples), seed)
    validation = [(net.fields(im)[0], visible(texture, im)[::4, ::4]) for im in val]
    reference = np.concatenate([f[m] for f, m in validation])
    limits = {}
    for q in (0.95, 0.99, 0.995):
        threshold = float(np.quantile(reference, q))
        limit = max(groups(f, m, threshold)[0] for f, m in validation)
        limits[str(q)] = (threshold, limit)
    return net, limits


def proposals(net, texture, image, limits):
    area = visible(texture, image)
    field = net.fields(image)[0]
    for name, (level, limit) in limits.items():
        mass, mask = groups(field, area[::4, ::4], level)
        if mass <= limit:
            continue
        raw = np.zeros_like(area)
        raw[::4, ::4] = mask
        region = hull(raw)
        yield name, mass, region, region & area


def run(root, cache, seed):
    train, val = (load_normals(root / g / "good") for g in ("train", "validation"))
    inventory = DualInventory.learn(train, val, seed, check_surplus=True)
    texture = InventoryTexture.learn(inventory, train, val, seed)
    net, limits = fit(texture, train, val, seed)
    old = read(Path("normal_parts_trim_live.json.xz"))[str(seed)]
    rows = {}
    for key, image, prior, truth in verified_masks(root, cache, str(seed), old):
        for name, mass, region, free in proposals(net, texture, image, limits):
            rows.setdefault(key, {})[name] = [
                mass,
                *[[score(m, truth), score(m & prior, truth)] for m in (region, free)],
            ]
    return {"changes": rows, "limits": limits}


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    seed = int(sys.argv[1])
    data = run(Path(sys.argv[2]), Path(sys.argv[3]), seed)
    with lzma.open(Path(sys.argv[4]) / f"{seed}.json.xz", "xt") as f:
        json.dump(data, f, allow_nan=False)

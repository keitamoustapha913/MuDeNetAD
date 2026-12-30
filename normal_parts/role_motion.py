"""Estimate possible vacancy extensions from normal foreground changes and travel."""

import cv2 as cv
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from torch import nn

from .landmark_targets import correspondence
from .role_ownership import METHODS, outlines
from .vacancy import descriptors

POLICIES = (*METHODS, "nearest_travel", "transferred_travel", "learned_travel")


def variable_pixels(fields, shape):
    variation = cv.resize(fields.std(0), shape[::-1])
    if np.ptp(variation) == 0:
        return np.zeros(shape, bool)
    level = cv.threshold((variation * 255).astype("B"), 0, 255, cv.THRESH_OTSU)[0] / 255
    return variation > level


def encode(delta, role, k):
    return torch.cat([delta, nn.functional.one_hot(role, k).float()], -1)


@torch.random.fork_rng(devices=[])
def movement(ordered, centers, scale, seed):
    """Discriminate within-role displacement from uniform offsets."""
    torch.manual_seed(seed)
    n, k, _ = ordered.shape
    z = torch.tensor(ordered - centers, dtype=torch.float32)
    net = nn.Sequential(
        nn.Linear(2 + k, 32), nn.SiLU(), nn.Linear(32, 16), nn.SiLU(), nn.Linear(16, 1)
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.01)
    for _ in range(500):
        role = torch.randint(k, (256,))
        delta = (
            z[torch.randint(n, (256,)), role] - z[torch.randint(n, (256,)), role]
        ) / scale[role, None]
        neg = (torch.rand_like(delta) - 0.5) * 4
        loss = (
            nn.functional.softplus(-net(encode(delta, role, k))).mean()
            + nn.functional.softplus(net(encode(neg, role, k))).mean()
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval()


@torch.no_grad()
def extensions(fields, shape, points, validation, vacancy, owner, seed):
    ordered = correspondence(points)
    centers = ordered.mean(0)
    k = len(centers)
    scale = torch.tensor(
        [np.sqrt(mask.sum() * 4 / np.pi) for mask in vacancy.masks], dtype=torch.float32
    )
    with torch.enable_grad():
        net = movement(ordered, centers, scale, seed)
    held = np.stack(
        [a[linear_sum_assignment(cdist(centers, a))[1]] for a in validation]
    )
    variable = variable_pixels(fields, shape)
    y, x = np.where(variable)
    xy = np.column_stack([x, y])
    additions = []
    for r in range(k):

        def score(delta, r=r):
            z = torch.tensor(delta.reshape(-1, 2), dtype=torch.float32) / scale[r]
            return net(encode(z, torch.full((len(z),), r), k)).sigmoid().numpy().ravel()

        # A radial control and a directional network both retain 95% of travel.
        travel = held[:, None, r] - ordered[None, :, r]
        radius = np.percentile(np.linalg.norm(travel, axis=-1), 95)
        limit = np.percentile(score(travel), 5)
        offset = xy - centers[r]
        radial = np.zeros(shape, bool)
        radial[y, x] = np.linalg.norm(offset, axis=1) < radius
        _, nearest, transferred = outlines(radial, r, centers, owner)
        directional = np.zeros(shape, bool)
        directional[y, x] = score(offset) > limit
        learned = outlines(directional, r, centers, owner)[2]
        additions.append((nearest, transferred, learned))
    return additions


def foreground(images, vacancy):
    return np.concatenate(
        [
            vacancy.score(np.stack([descriptors(im) for im in batch]))
            for batch in np.array_split(images, 10)
            if len(batch)
        ]
    )


def prepare(images, rows, vacancy, owner, seed, fields=None):
    return extensions(
        foreground(images, vacancy) if fields is None else fields,
        images.shape[1:3],
        rows["train"][:, :-1, :2],
        rows["val"][:, :-1, :2],
        vacancy,
        owner,
        seed,
    )


def expand(options, extra):
    _, nearest, transferred = options
    return (
        *options,
        nearest | extra[0],
        transferred | extra[1],
        transferred | extra[2],
    )

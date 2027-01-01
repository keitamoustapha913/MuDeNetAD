"""Find a closed normal region containing the learned moving parts."""

from dataclasses import replace

import cv2 as cv
import numpy as np
import torch
from torch import nn

from . import shared_extras as extras
from . import shared_roaming as roaming


def enclosing_region(reference, points):
    """Stop when all centers first connect. An open route to the frame vetoes the region."""
    if not len(points):
        return None
    kernel = np.ones((3, 3), "B")
    edge = cv.morphologyEx(reference, cv.MORPH_GRADIENT, kernel)
    for level in np.unique(edge):
        _, labels = cv.connectedComponents((edge <= level).astype("B"), connectivity=8)
        ids = labels[points[:, 0], points[:, 1]]
        if not ids[0] or np.any(ids != ids[0]):
            continue
        mask = labels == ids[0]
        if mask[[0, -1]].any() or mask[:, [0, -1]].any():
            return None
        return cv.dilate(mask.astype("B"), kernel)
    return None


def discover(moving, train, valid):
    if moving is None or not len(train) or not len(valid):
        return None
    images = list(map(roaming.thumb, train))
    _, centers = roaming.dense(
        moving.net, images + list(map(roaming.thumb, valid)), moving.template
    )
    if centers.shape[1] < moving.count:
        return None
    points = centers[:, : moving.count].reshape(-1, 2)
    return enclosing_region(np.median(images, axis=0).astype("B"), points)


def adapt(inspector, area):
    """Share one replacement area between count and substitution predictions."""
    if area is None:
        return inspector
    layer = inspector.base
    moving = replace(layer.base.moving, area=area)
    types = replace(layer.types, moving=moving) if layer.types is not None else None
    adapted = replace(layer, base=replace(layer.base, moving=moving), types=types)
    masks = (
        replace(inspector.extras, types=types) if inspector.extras is not None else None
    )
    return replace(inspector, base=adapted, extras=masks)


def learn(sources, images, valid, seed):
    inspector = extras.Inspector.learn(sources, images, valid, seed)
    return adapt(inspector, discover(inspector.base.base.moving, images, valid))


@torch.random.fork_rng(devices=[])
def train_control(ims, mask, seed):
    torch.manual_seed(seed)
    x = torch.tensor(np.stack(ims), dtype=torch.float32)[:, None] / 128 - 1
    y = torch.tensor(mask, dtype=torch.float32)[None, None]
    net = nn.Sequential(
        nn.Conv2d(1, 8, 5, padding=2),
        nn.SiLU(),
        nn.Conv2d(8, 8, 3, padding=2, dilation=2),
        nn.SiLU(),
        nn.Conv2d(8, 8, 3, padding=4, dilation=4),
        nn.SiLU(),
        nn.Conv2d(8, 1, 1),
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.01)
    for i in range(160):
        b = x[torch.randint(len(x), (4,))]
        z = net(b)
        loss = nn.functional.binary_cross_entropy_with_logits(z, y.expand_as(z))
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval()


@torch.no_grad()
def network_region(net, image):
    x = torch.tensor(roaming.thumb(image), dtype=torch.float32)[None, None] / 128 - 1
    return cv.resize(net(x)[0, 0].numpy(), image.shape[1::-1]) > 0

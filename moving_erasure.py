"""Estimate missing material around independently rediscovered centers."""

import cv2 as cv
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from moving_evidence import SIDE
from normal_parts.mobile_parts import gray_grid, ranked, train_centers
from normal_parts.motif_presence import place
from normal_parts.object_quantity import align


def material(bank):
    median = bank.mean(1).median(0).values
    pixels = ((median + 1) * 127.5).clamp(0, 255).byte().numpy()
    return torch.from_numpy(cv.threshold(pixels, 0, 1, cv.THRESH_OTSU)[1]).float()


def corrupt(images, mask):
    n = len(images)
    noise = torch.randn(n, 1, 3, 3)
    field = F.interpolate(noise, size=(SIDE, SIDE), mode="bicubic", align_corners=False)
    hidden = field > torch.rand(n, 1, 1, 1) * 1.5
    hidden[: n // 4] = False
    background = images.flatten(2).quantile(0.2, dim=2)[:, :, None, None]
    fill = background + torch.randn_like(images) * 0.08
    return torch.where(hidden, fill, images), hidden[:, 0] * mask


@torch.random.fork_rng(devices=[])
def train_repair(bank, seed, steps=400):
    torch.manual_seed(seed)
    template = material(bank)
    net = nn.Sequential(
        nn.Flatten(),
        nn.Linear(SIDE * SIDE, 128),
        nn.SiLU(),
        nn.Linear(128, 128),
        nn.SiLU(),
        nn.Linear(128, SIDE * SIDE),
        nn.Unflatten(1, (SIDE, SIDE)),
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.003)
    for i in range(steps):
        x = bank[torch.randint(len(bank), (64,))].rot90(i % 4, (-1, -2))
        if i % 8 >= 4:
            x = x.flip(-1)
        damaged, target = corrupt(x, template)
        logits = net(damaged.mean(1))
        loss = F.binary_cross_entropy_with_logits(logits, target)
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval()


def extract(images, search, rows):
    crops = np.stack(
        [
            [
                cv.resize(p, (SIDE, SIDE), interpolation=cv.INTER_AREA)
                for p in align(im, search, row)
            ]
            for im, row in zip(images, rows, strict=True)
        ]
    )
    return torch.from_numpy(crops).float().mean(-1) / 127.5 - 1


@torch.no_grad()
def estimates(net, crops):
    x = crops.flatten(0, 1)
    result = []
    for batch in x.split(256):
        y = [
            net(batch.rot90(i, (-1, -2))).sigmoid().rot90(-i, (-1, -2))
            for i in range(4)
        ]
        result.append(torch.stack(y).mean(0))
    return torch.cat(result).reshape(crops.shape).numpy()


def project(shape, center, estimate, width):
    mask = cv.resize(estimate.astype("f"), (width, width)) > 0.5
    return place(shape, center[:2], mask)


def candidate_masks(
    shape, points, predictions, limit, spare, template, width, weak=None
):
    weights = predictions.sum((1, 2))
    valid = (points[:, 2] > spare) & (weights > limit)
    if not valid.any():
        return {}
    j = np.where(valid, weights, -np.inf).argmax()
    masks = {
        "whole": project(shape, points[j], template, width),
        "erased": project(shape, points[j], predictions[j], width),
    }
    if weak is not None and points[j, 2] < weak:
        masks.update(confirmed=masks["erased"], component=masks["whole"])
    return masks


class Review:
    @torch.random.fork_rng(devices=[])
    def __init__(self, train, valid, search, points, bank, seed):
        self.search = search
        self.shape = train.shape[1:3]
        self.width = 4 * round(search.outer * max(self.shape) / 192) + 1
        k = search.count
        crops = bank[:, :k].flatten(0, 1)
        self.template = material(crops).numpy()
        self.centers = train_centers(train, points[:, :k, :2], seed, augment=False)
        self.repair = train_repair(crops, seed)
        rows = [self.locate(im) for im in valid]
        self.spare = max(row[k, 2] for row in rows)
        self.weak = min(row[k - 1, 2] for row in rows)
        held = extract(valid, search, [row[:k] for row in rows])
        self.limit = estimates(self.repair, held).sum((2, 3)).max()

    @torch.no_grad()
    def locate(self, im):
        field = self.centers(torch.from_numpy(gray_grid(im)[None]))[0].numpy()
        return ranked(
            field, round(1.2 * self.search.outer), self.search.count, im.shape
        )

    def predict(self, image):
        points = self.locate(image)[:-1]
        tiles = extract([image], self.search, [points])
        estimates_for_image = estimates(self.repair, tiles)[0]
        return candidate_masks(
            self.shape,
            points,
            estimates_for_image,
            self.limit,
            self.spare,
            self.template,
            self.width,
            self.weak,
        )

    def refine(self, image, previous, *, whole=False):
        """Apply the confirmed correction to a previous inventory mask."""
        if image.shape[:2] != self.shape or previous.shape != self.shape:
            raise ValueError("Unexpected frame or prediction shape")
        return self.predict(image).get("component" if whole else "confirmed", previous)

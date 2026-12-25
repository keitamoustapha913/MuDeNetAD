"""Segment enlarged copies of motifs discovered on normal training images."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch
from torch.nn import functional as F

from .discontinuity import SurfaceNet
from .patch_break import align, patches


def examples(train, types):
    rows = [types.locate(types.search, types.center, im) for im in train]
    tiles = align(patches(train, rows), types.template)[0]
    _, mask = cv.threshold(types.template, 0, 1, cv.THRESH_OTSU)
    if mask.mean() > 0.5:
        mask = 1 - mask
    if mask.mean() < 0.05:
        return None
    return tiles, mask


def grid(im):
    return cv.resize(
        cv.cvtColor(im, cv.COLOR_BGR2GRAY),
        None,
        fx=0.25,
        fy=0.25,
        interpolation=cv.INTER_AREA,
    )


def paste(im, data, rng, active):
    tiles, mask = data
    y, x = (rng.integers(d - 63) for d in im.shape)
    tile = im[y : y + 64, x : x + 64].astype("f")
    if not active:
        return tile, np.zeros_like(tile)
    source = tiles[rng.integers(len(tiles))].astype("f")
    gain = rng.uniform(0.25, 1.15)
    source = source * gain + rng.uniform(-30, 60)
    support = mask
    k = rng.integers(0, 5)
    if k:
        support = cv.dilate(
            mask, cv.getStructuringElement(cv.MORPH_ELLIPSE, (2 * k + 1,) * 2)
        )
    mat = cv.getRotationMatrix2D(
        (23.5, 23.5), rng.uniform(0, 360), rng.uniform(1.45, 3.4) / 4
    )
    mat[:, 2] += rng.uniform(10, 54, 2) - 23.5
    alpha = cv.warpAffine(np.float32(support), mat, (64, 64))
    src = cv.warpAffine(source, mat, (64, 64), borderMode=cv.BORDER_REFLECT)
    a = cv.GaussianBlur(alpha, (3, 3), rng.uniform(0.3, 0.85))
    return np.clip(tile + a * (src - tile), 0, 255), alpha


def fit(train, data, seed, steps):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    ims = [grid(im) for im in train]
    net = SurfaceNet(1).to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(net.parameters(), lr=0.004)
    for i in range(steps):
        if i == steps * 4 // 5:
            opt.param_groups[0]["lr"] = 0.0006
        pairs = [
            paste(ims[k], data, rng, j % 4 != 0)
            for j, k in enumerate(rng.integers(len(ims), size=12))
        ]
        x, y = map(np.stack, zip(*pairs))
        pred = net(torch.from_numpy(x[..., None]))
        loss = F.binary_cross_entropy_with_logits(
            pred, F.avg_pool2d(torch.from_numpy(y), 2), pos_weight=torch.tensor(2.0)
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval()


@dataclass
class ScaleTransfer:
    net: torch.nn.Module
    limit: float

    @classmethod
    def learn(cls, train, val, types, seed, *, steps=700):
        if types is None or min(grid(train[0]).shape) < 64:
            return None
        data = examples(train, types)
        if data is None:
            return None
        with torch.random.fork_rng(devices=[]):
            net = fit(train, data, seed, steps)
        model = cls(net, 0.0)
        model.limit = max(float(model.fields(im)[1].max()) for im in val)
        return model

    @torch.no_grad()
    def fields(self, im):
        gray = grid(im)
        h, w = gray.shape
        x = torch.tensor(np.pad(gray, ((0, -h % 4), (0, -w % 4)), mode="reflect"))[
            None, :, :, None
        ]
        views = [self.net(x.rot90(i, (1, 2))).rot90(-i, (1, 2))[0] for i in range(4)]
        p = torch.stack(views).mean(0).sigmoid().numpy()
        p = cv.resize(p, None, fx=2, fy=2)[:h, :w]
        n, l = cv.connectedComponents(np.uint8(p > 0.5))
        score = np.bincount(l.ravel(), weights=(p**2).ravel(), minlength=n)
        score[0] = 0
        return l, score

    def predict(self, im):
        l, v = self.fields(im)
        return cv.resize(np.float32(v[l] > self.limit), im.shape[1::-1]) > 0.5

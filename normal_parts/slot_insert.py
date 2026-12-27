"""Recognize inserted material while retaining the usual object in each slot."""

import cv2 as cv
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .constellation import chroma, discover, measurements, regions
from .discontinuity import SurfaceNet


def examples(train, centers):
    bg = np.median(train[::5], axis=0).astype("B")
    patches = []
    for im in train[::3]:
        for x, y in centers.round().astype(int):
            a = im[y - 48 : y + 48, x - 48 : x + 48]
            b = bg[y - 48 : y + 48, x - 48 : x + 48]
            if a.shape != (96, 96, 3):
                continue
            fg = cv.absdiff(a, b).max(2) > 40
            count, lab, stats, _ = cv.connectedComponentsWithStats(np.uint8(fg))
            area = stats[1:, 4]
            if count < 2:
                continue
            mask = lab == (1 + area.argmax())
            if mask[[0, -1]].any() or mask[:, [0, -1]].any():
                continue
            patches.append(np.dstack([a, b, mask]))
    return bg, np.stack(patches) if patches else None


def augment(patch, source, rng, mode):
    n = len(patch)
    im = patch[:, :, :3].copy()
    target = patch[:, :, 6].copy()
    if mode == 0:
        return im, target
    alpha = np.zeros((n, n), "f")
    center = rng.integers(n // 4, n * 3 // 4, 2)
    if mode == 1:
        alpha = source[:, :, 6].astype("f")
        tint = rng.integers(10, 250, 3)
        obj = source[:, :, :3].astype("f")
        surface = obj / np.maximum(obj.max(2, keepdims=True), 1)
        surface = (0.4 + 0.6 * obj.max(2, keepdims=True) / 255) * tint + surface * 8
    else:
        length = rng.uniform(17, 34)
        width = rng.uniform(4, 17)
        angle = rng.uniform(0, 180)
        if mode == 2:
            cv.ellipse(
                alpha,
                tuple(center.tolist()),
                (round(length), round(width)),
                angle,
                0,
                360,
                1,
                -1,
            )
        else:
            corners = cv.boxPoints(
                (tuple(center.tolist()), (2 * length, 2 * width), angle)
            )
            cv.fillConvexPoly(alpha, np.int32(corners), 1)
        tint = rng.uniform(10, 245, 3)
        if mode == 3:
            tint = np.median(source[:, :, :3][source[:, :, 6] > 0], axis=0)
        if mode == 4:
            tint = rng.uniform(0.15, 0.55) * tint
        noise = cv.resize(rng.uniform(0.4, 1.3, (16, 16)).astype("f"), (n, n))
        surface = noise[:, :, None] * tint
    if mode != 1:
        alpha[target > 0] = 0
    target[alpha > 0.5] = 2
    weight = cv.GaussianBlur(alpha, (5, 5), rng.uniform(0.4, 1.3))[..., None]
    return np.uint8((im + weight * (surface - im)).clip(0, 255)), target


def learn(patches, bank, seed, steps=650):
    rng = np.random.default_rng(seed)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        net = SurfaceNet(6)
        net.head[-1] = nn.Conv2d(16, 3, 1)
        net = net.to(memory_format=torch.channels_last)
        opt = torch.optim.AdamW(net.parameters(), lr=0.004)
        for step in range(steps):
            if step == steps * 4 // 5:
                opt.param_groups[0]["lr"] = 0.0006
            batch = []
            targets = []
            for j, (k, i) in enumerate(rng.integers(len(patches), size=(15, 2))):
                p = patches[k]
                im, t = augment(p, bank[i % len(bank)], rng, j % 5)
                y, x = rng.integers(0, 33, 2)
                batch.append(np.dstack([im, p[:, :, 3:6]])[y : y + 64, x : x + 64])
                targets.append(t[y : y + 64, x : x + 64])
            scores = net.logits(torch.from_numpy(np.stack(batch)))
            target = (
                F.one_hot(torch.from_numpy(np.stack(targets)).long(), 3)
                .permute(0, 3, 1, 2)
                .float()
            )
            loss = F.cross_entropy(
                scores, F.avg_pool2d(target, 2), weight=torch.tensor([1.0, 2.0, 3.0])
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
    return net.eval()


@torch.no_grad()
def fields(net, bg, im):
    x = torch.from_numpy(np.dstack([im, bg])[None])
    result = net.logits(x).softmax(1)[0].permute(1, 2, 0).numpy()
    return cv.resize(result, im.shape[1::-1])


def grow(mask):
    return (
        cv.dilate(np.uint8(mask), cv.getStructuringElement(cv.MORPH_CROSS, (3, 3))) > 0
    )


def dominant(mask):
    n, labels, stats, _ = cv.connectedComponentsWithStats(np.uint8(mask))
    return labels == (1 + stats[1:, 4].argmax()) if n > 1 else mask


def scene_samples(train, bg, cut, seed):
    data = []
    rng = np.random.default_rng(seed)
    for im in train[::3]:
        for _ in range(14):
            y, x = rng.integers([0, 0], np.array(im.shape[:2]) - 95)
            c = im[y : y + 96, x : x + 96]
            fg = chroma(c) > cut
            data.append(np.dstack([c, bg[y : y + 96, x : x + 96], fg]))
    return np.stack(data)


class SlotInsert:
    @classmethod
    def fit(cls, train, seed):
        found = discover(train)
        if found is None:
            return None
        centers, cut = found
        bg, bank = examples(train, centers)
        if bank is None:
            return None
        model = cls()
        model.net = learn(scene_samples(train, bg, cut, seed), bank, seed)
        model.bg = bg
        model.cut = cut
        model.count = len(centers)
        model.labels = regions(bg.shape[:2], centers)
        gray = cv.cvtColor(bg, cv.COLOR_BGR2GRAY)
        threshold = cv.threshold(gray, 0, 1, cv.THRESH_OTSU)[0]
        model.inside = cv.erode(np.uint8(gray < threshold), np.ones((15, 15), "B")) > 0
        return model

    def responses(self, im):
        field = fields(self.net, self.bg, im)
        x = measurements(im, self.cut, self.labels, self.count)[0][:, 0]
        opts = {}
        valid = self.labels >= 0
        for key, threshold in [("soft", 0.25), ("base", 0.5), ("firm", 0.8)]:
            active = valid & (field[:, :, 2] > threshold)
            active &= self.inside
            for name, f in [
                ("bright", im.max(2) > 55),
                ("diff", cv.absdiff(im, self.bg).max(2) > 14),
                ("none", active),
            ]:
                mask = dominant(
                    cv.morphologyEx(
                        np.uint8(active & f), cv.MORPH_CLOSE, np.ones((5, 5), "B")
                    )
                    > 0
                )
                opts[key + name] = mask
                opts[key + name + "wide"] = grow(mask)
        return int(x.min()), int(x.max()), opts

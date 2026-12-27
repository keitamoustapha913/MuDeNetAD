"""Identify local color loss on aligned, repeated end components."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch
from torch import nn

from .bridge import Bridge, chroma, ends


def slices(model, im):
    boxes = ends(im, model.cut)
    if len(boxes) != 2:
        return []
    data = []
    for i, (x, y, w, h) in enumerate(boxes):
        j = np.argmin(abs(model.heights - h))
        th = int(model.heights[j] + 0.6 * model.pitch)
        tw = round(model.depth * 1.25)
        mat = np.float32(
            [
                [-1 if i else 1, 0, x + model.depth if i else x + w - model.depth],
                [0, 1, y + (h - th) * 0.5],
            ]
        )
        data.append(
            (
                int(j),
                mat,
                cv.warpAffine(
                    im, mat, (tw, th), flags=cv.WARP_INVERSE_MAP | cv.INTER_LINEAR
                ),
            )
        )
    return data


def channel(im):
    return chroma(im).astype("f") / 255


def align(im, ref):
    h, w = im.shape[:2]
    m = np.eye(2, 3, dtype="f")
    try:
        _, m = cv.findTransformECC(
            ref, channel(im), m, cv.MOTION_EUCLIDEAN, (3, 30, 0.0001), None, 5
        )
    except cv.error:
        m = np.eye(2, 3, dtype="f")
    return cv.warpAffine(im, m, (w, h), flags=cv.WARP_INVERSE_MAP | cv.INTER_LINEAR), m


def batch(group):
    ref = np.mean([channel(im) for im in group], 0)
    for _ in range(2):
        rows = [align(im, ref) for im in group]
        ref = np.median([channel(im) for im, m in rows], 0)
    return ref, np.array([im for im, m in rows])


def stats(stack):
    a = np.stack([channel(im) for im in stack])
    return a.mean(0), a.std(0) + 0.025


def inputs(mean, std, x):
    return np.stack((mean, std, x, (mean - x) / std * 0.1), 0)


def sample(rng, prior, data):
    j = int(rng.integers(len(data)))
    im = data[j][rng.integers(len(data[j]))]
    avg, sd = prior[j]
    y, x = rng.integers([0, 0], np.array(avg.shape) - 32)
    region = np.s_[y : y + 32, x : x + 32]
    a = avg[region]
    b = sd[region]
    v = channel(im[region])
    label = np.zeros_like(a)
    if rng.random() < 0.75:
        center = tuple(map(int, rng.integers(0, 32, 2)))
        size = tuple(map(int, rng.integers(4, 17, 2)))
        cv.ellipse(label, center, size, rng.uniform(0, 180), 0, 360, 1, -1)
        weight = cv.GaussianBlur(label, (7, 7), rng.uniform(0.5, 2.5))
        v = (
            v * (1 - weight)
            + rng.uniform(0, 1) * np.maximum(0, v - rng.uniform(0.04, 0.65)) * weight
        )
        label *= a > 0.35
    return inputs(a, b, v), label


def fit(prior, data, seed, steps=400):
    rng = np.random.default_rng(seed)
    pairs = [sample(rng, prior, data) for _ in range(3000)]
    x, y = [torch.from_numpy(np.stack(arr)) for arr in zip(*pairs)]
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        layers = []
        for i, d in enumerate([1, 2, 2, 1]):
            layers.extend(
                [
                    nn.Conv2d(
                        4 if i == 0 else 8, 8, 3, dilation=d, padding=d, bias=False
                    ),
                    nn.BatchNorm2d(8),
                    nn.SiLU(),
                ]
            )
        net = nn.Sequential(*layers, nn.Conv2d(8, 1, 1)).to(
            memory_format=torch.channels_last
        )
        opt = torch.optim.AdamW(net.parameters(), lr=0.004)
        for _ in range(steps):
            k = torch.randint(len(y), (16,))
            z = net(x[k].contiguous(memory_format=torch.channels_last))[:, 0]
            loss = nn.functional.binary_cross_entropy_with_logits(z, y[k])
            opt.zero_grad()
            loss.backward()
            opt.step()
    return net.eval()


@torch.no_grad()
def fields(net, prior, im):
    a, b = prior
    x = channel(im)
    z = inputs(a, b, x)
    logits = net(torch.from_numpy(z)[None])[0, 0].numpy()
    return z[3], logits


def core(stack, cut):
    low = np.stack([channel(im) for im in stack]).min(0)
    values = low[low > cut / 255]
    if not len(values):
        return np.zeros_like(low, bool)
    limit = cv.threshold(np.uint8(values * 255), 0, 1, cv.THRESH_OTSU)[0]
    return (low > cut / 255) & (low > limit / 255)


def scores(net, prior, im, stable):
    z, l = fields(net, prior, im)
    prob = 1 / (1 + np.exp(-np.clip(l, -60, 60)))
    return z, l, np.stack([cv.blur(k, (7, 7)) for k in (z, stable * z, stable * prob)])


def grow(active, peak, radius):
    labels = cv.connectedComponents(active.astype("uint8"))[1]
    index = labels[peak]
    if index == 0:
        return np.zeros_like(active, bool)
    kernel = cv.getStructuringElement(
        cv.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1)
    )
    return cv.dilate(np.uint8(labels == index), kernel) > 0


@dataclass
class Tab:
    model: Bridge
    refs: list
    priors: list
    cores: list
    net: nn.Module
    limits: np.ndarray

    @classmethod
    def learn(cls, train, val, seed):
        model = Bridge.learn(train, val, seed)
        if model is None:
            return None
        groups = [[] for _ in model.heights]
        for image in train:
            for j, _, im in slices(model, model.orient(image)):
                groups[j].append(im)
        if any(len(group) < 2 or min(group[0].shape[:2]) <= 32 for group in groups):
            return None
        refs, data = zip(*(batch(group) for group in groups))
        priors = [stats(stack) for stack in data]
        cores = [core(stack, model.cut) for stack in data]
        net = fit(priors, data, seed)
        limits = np.zeros(3)
        for j, stack in enumerate(data):
            for im in stack:
                limits = np.maximum(
                    limits, scores(net, priors[j], im, cores[j])[2].max((1, 2))
                )
        for image in val:
            for j, _, im in slices(model, model.orient(image)):
                warped, _ = align(im, refs[j])
                limits = np.maximum(
                    limits, scores(net, priors[j], warped, cores[j])[2].max((1, 2))
                )
        return cls(model, refs, priors, cores, net, limits)

    def options(self, image):
        im = self.model.orient(image)
        masks = {
            tag: np.zeros(im.shape[:2], bool)
            for tag in ("all", "stable", "network", "combined")
        }
        radius = round(self.model.pitch / 16)
        for j, m, patch in slices(self.model, im):
            warped, t = align(patch, self.refs[j])
            mat = np.float32(m @ np.vstack([t, [0, 0, 1]]))
            z, l, heat = scores(self.net, self.priors[j], warped, self.cores[j])
            for tag, index in [
                ("all", 0),
                ("stable", 1),
                ("network", 2),
                ("combined", 2),
            ]:
                score = heat[index]
                peak = np.unravel_index(score.argmax(), score.shape)
                if score[peak] <= self.limits[index]:
                    continue
                mask = grow(l > -1 if tag == "network" else z > 0.1, peak, radius)
                masks[tag] |= (
                    cv.warpAffine(np.float32(mask), mat, im.shape[1::-1]) > 0.5
                )
        return {tag: mask.T if self.model.axis else mask for tag, mask in masks.items()}

    def refine(self, image, prior):
        return prior if prior.any() else self.options(image)["combined"]

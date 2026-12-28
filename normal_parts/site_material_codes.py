"""Discover repeatable material classes without supplying a foreground or positions."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch
from torch import nn


def patches(image, stride=8):
    color = image.astype("f") / 255
    gray = cv.cvtColor(color, cv.COLOR_BGR2GRAY)
    bands = [abs(gray - cv.blur(gray, (k, k))) for k in (3, 7, 17)]
    raw = np.dstack([color, *bands])
    fields = [cv.blur(raw, (k, k))[::stride, ::stride] for k in (13, 39)]
    return np.concatenate(fields, axis=2)


def fit(data, seed, *, codes=8, steps=500, shuffle=False):
    """Maximize mutual information of two predictions at corresponding sites."""
    x = torch.from_numpy(data).flatten(1, 2)
    mean = x.mean((0, 1))
    scale = x.std((0, 1)).clamp_min(1e-4)
    x = (x - mean) / scale
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        net = nn.Sequential(
            nn.Linear(x.shape[-1], 48),
            nn.SiLU(),
            nn.Linear(48, 32),
            nn.SiLU(),
            nn.Linear(32, codes),
        )
        opt = torch.optim.AdamW(net.parameters(), lr=0.005)
        for _ in range(steps):
            sites = torch.randint(x.shape[1], (1024,))
            photos = torch.randint(len(x), (2, 1024))
            if shuffle:
                sites = torch.randint(x.shape[1], (2, 1024))
            a, b = net(x[photos, sites]).softmax(-1).unbind()
            joint = a.T @ b
            joint = (joint + joint.T) / (2 * len(a))
            marginal = joint.sum(0)
            loss = 2 * torch.special.entr(marginal.clamp_min(1e-8)).sum()
            loss = torch.special.entr(joint.clamp_min(1e-8)).sum() - loss
            opt.zero_grad()
            loss.backward()
            opt.step()
    return net.eval(), mean, scale


@torch.no_grad()
def encode(model, data):
    net, mean, scale = model
    x = torch.from_numpy(data)
    return torch.cat([net((b - mean) / scale).softmax(-1) for b in x.split(8)]).numpy()


def regions(probability):
    """Retain connected interiors with enough space for a full texture patch."""
    labels = probability.argmax(-1)
    result = []
    for code in np.unique(labels):
        n, components = cv.connectedComponents(np.uint8(labels == code))
        for index in range(1, n):
            mask = components == index
            if mask.sum() < 0.05 * mask.size:
                continue
            distance = cv.distanceTransform(np.pad(mask.astype("B"), 1), cv.DIST_L2, 5)[
                1:-1, 1:-1
            ]
            if distance.max() >= min(mask.shape) * 0.06:
                result.append((mask, code))
    return result


def fields(prob, parts):
    """Measure departures from the expected material within each region."""
    return np.array([1 - prob[mask, code].mean() for mask, code in parts])


def outline(prob, parts, limit):
    values = fields(prob, parts)
    whole = np.zeros(prob.shape[:2], bool)
    local = whole.copy()
    for (mask, code), score, threshold in zip(parts, values, limit, strict=True):
        if score > threshold:
            whole |= mask
            local |= mask & (prob[:, :, code] < 0.5)
    return whole, local


def interiors(reference):
    parts = []
    for mask, code in regions(reference):
        _, _, w, h = cv.boundingRect(mask.astype("B"))
        if mask.sum() > 0.4 * w * h:
            parts.append((mask, code))
    return parts


@torch.no_grad()
def describe(model, parts, data):
    net, mean, scale = model
    x = torch.from_numpy(data)
    hidden = net[:2]((x - mean) / scale).numpy()
    rows = []
    for mask, _ in parts:
        features = hidden[:, mask]
        rows.append(np.hstack([features.mean(1), features.std(1)]))
    return np.stack(rows, 1)


def summarize_images(model, parts, images):
    rows = []
    for start in range(0, len(images), 16):
        data = np.stack([patches(im) for im in images[start : start + 16]])
        rows.append(describe(model, parts, data))
    return np.concatenate(rows)


def distance(x, center, precision):
    z = x - center
    return np.einsum("nrd,rde,nre->nr", z, precision, z)


def calibrate(train, validation):
    center = train.mean(0)
    z = train - center
    covariance = np.einsum("nrd,nre->rde", z, z) / len(z)
    variance = covariance.diagonal(axis1=1, axis2=2).mean(-1)
    ridge = np.maximum(variance * 0.1, 1e-8)[:, None, None]
    precision = np.linalg.inv(covariance + np.eye(covariance.shape[-1]) * ridge)
    return center, precision, distance(validation, center, precision).max(0)


@dataclass
class MaterialCodes:
    model: tuple
    parts: list
    limits: tuple
    disagreement: np.ndarray

    @classmethod
    def learn(cls, train, validation, seed):
        sample = np.stack([patches(im) for im in train[::6]])
        model = fit(sample, seed)
        reference = encode(model, sample).mean(0)
        parts = interiors(reference)
        if len({code for _, code in parts}) < 2:
            return None
        val = np.stack([patches(im) for im in validation])
        probabilities = encode(model, val)
        if np.mean(probabilities.argmax(3) == reference.argmax(2)) < 0.9:
            return None
        return cls.from_parts(model, parts, train, validation, val, probabilities)

    @classmethod
    def from_parts(cls, model, parts, train, validation, val=None, probabilities=None):
        if val is None:
            val = np.stack([patches(im) for im in validation])
        if probabilities is None:
            probabilities = encode(model, val)
        statistics = summarize_images(model, parts, train)
        limits = calibrate(statistics, describe(model, parts, val))
        disagreement = np.max([fields(p, parts) for p in probabilities], axis=0)
        return cls(model, parts, limits, disagreement)

    def options(self, image):
        x = patches(image)[None]
        prob = encode(self.model, x)[0]
        center, precision, limit = self.limits
        values = distance(describe(self.model, self.parts, x), center, precision)[0]
        changed = fields(prob, self.parts) > 1.5 * self.disagreement
        full = np.zeros(prob.shape[:2], bool)
        adaptive = full.copy()
        for i, (mask, code) in enumerate(self.parts):
            if values[i] > limit[i]:
                full |= mask
                adaptive |= mask & (prob[:, :, code] < 0.5) if changed[i] else mask
        return {
            name: cv.resize(
                m.astype("B"), image.shape[1::-1], interpolation=cv.INTER_NEAREST
            )
            > 0
            for name, m in (("material_whole", full), ("material", adaptive))
        }

    def predict(self, image):
        return self.options(image)["material"]

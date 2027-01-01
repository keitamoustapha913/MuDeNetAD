"""Predict a patch from normal images selected using other regions."""

import cv2 as cv
import torch
from torch.nn import functional as F

from .shared_totals import blocks, flatten

MODES = ("site", "paired", "shifted", "other", "excess")


def appearance(bank):
    return blocks(bank).mean(2).sqrt()


def distances(query, reference):
    return (
        torch.cdist(query.transpose(0, 1), reference.transpose(0, 1))
        .square()
        .clamp_min(0)
    )


def weights(d):
    # A locally scaled kernel gives more support to similar healthy examples.
    radius = d.kthvalue(min(12, d.shape[-1] - 1), dim=-1).values.clamp_min(1e-6)
    return (-d / radius[..., None]).softmax(-1)


def learn_pairs(regions):
    d = distances(regions, regions)
    d.diagonal(dim1=1, dim2=2).fill_(torch.inf)
    w = weights(d)
    n, b, c = regions.shape
    predicted = (w @ regions.reshape(n, b * c)).view(b, n, b, c)
    err = (predicted - regions[None]).square().sum(-1).mean(1)
    baseline = ((regions - regions.mean(0)) * n / (n - 1)).square().sum(-1).mean(0)
    gain = 1 - err / baseline.clamp_min(1e-8)
    gain.fill_diagonal_(-torch.inf)
    best, source = gain.max(0)
    return source, best.clamp(0, 1)


class Pairs:
    def __init__(self, train):
        self.features = appearance(train)
        self.source, self.trust = learn_pairs(self.features)
        self.bank = blocks(train).transpose(0, 1).contiguous().flatten(2)
        self.scale = train.std(0, unbiased=False).square().sum(1).sqrt().clamp_min(0.05)

    def attention(self, context):
        d = distances(context, self.features)
        paired = weights(d)[self.source]
        other = weights((d.sum(0, keepdim=True) - d).clamp_min(0))
        return paired, other

    def predict(self, w):
        return flatten((w @ self.bank).transpose(0, 1).reshape(len(w[0]), 16, 64, -1))

    def fields(self, bank):
        paired, all_other = self.attention(appearance(bank))
        plain = torch.full_like(paired, 1 / len(self.features))
        adaptive = plain + (paired - plain) * self.trust[:, None, None]
        errors = []
        for w in (plain, adaptive, adaptive.roll(1, 1), all_other):
            prediction = self.predict(w)
            errors.append((bank - prediction).norm(dim=-1) / self.scale)
        errors.append((errors[1] - errors[0]).relu())
        return F.avg_pool2d(
            torch.stack(errors, 1).view(len(bank), len(errors), 32, 32),
            3,
            1,
            1,
            count_include_pad=False,
        )


class Alarm:
    def __init__(self, healthy):
        self.high = healthy.amax((0, 2, 3))
        self.low = healthy.transpose(0, 1).reshape(len(self.high), -1).quantile(0.95, 1)

    def masks(self, fields, shape, names=MODES):
        from masked_excess import grow

        for name, f, high, low in zip(
            names, fields.numpy(), self.high.tolist(), self.low.tolist(), strict=True
        ):
            if f.max() > high:
                image = cv.resize(f, shape[::-1])
                yield name, grow(image, high, low)

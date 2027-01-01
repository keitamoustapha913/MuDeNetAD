"""Model the dependence between two color differences given local brightness."""

import cv2 as cv
import numpy as np
import torch
from torch import nn

from context_tint import ColorModel, fit, measure


def whiten(net, x):
    estimate = net(x[..., :4])
    delta = x[..., 4:] - estimate[..., :2]
    first, second = delta.unbind(-1)
    slope = estimate[..., 4].tanh() * 2
    scale = nn.functional.softplus(estimate[..., 2:4]) + 0.35
    return torch.stack([first, second - slope * first], -1) / scale, scale


@torch.no_grad()
def fields(models, im):
    x = measure(im)
    z = torch.stack([whiten(net, x)[0] for net in models]).mean(0).numpy()
    for w in (3, 7):
        a = cv.blur(z, (w, w))
        yield np.linalg.norm(a, axis=2)
        yield np.abs(a[..., 1])


class PairedTint(ColorModel):
    scores = staticmethod(fields)

    @staticmethod
    def train_model(bank, seed):
        return fit(bank, seed, whiten, 5)

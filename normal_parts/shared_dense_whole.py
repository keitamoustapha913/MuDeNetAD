"""Complete a color warning only when a familiar body and its continuation agree."""

import cv2 as cv
import numpy as np
import torch

from . import shared_dense_fragment_pose as fragment


def patterns(template):
    bank = []
    for angle in range(0, 360, 3):
        mat = cv.getRotationMatrix2D((20.0, 20.0), angle, 2.0)
        mat[:, 2] += 24 - 20
        body = cv.warpAffine(template, mat, (49, 49))
        bank.append((body, mat))
    return bank


def match(old, bank):
    """Align the body alone so a nearby bright line cannot steer the pose."""
    x, y, w, h = cv.boundingRect(old.astype("B"))
    if not w or max(w, h) > 100:
        return None
    a = cv.copyMakeBorder(
        old[y : y + h, x : x + w].astype("f"), 30, 30, 30, 30, cv.BORDER_CONSTANT
    )
    area = old.sum()
    best = None
    for t, mat in bank:
        _, peak, _, (u, v) = cv.minMaxLoc(cv.matchTemplate(a, t, cv.TM_CCORR))
        score = 2 * peak / (area + t.sum())
        if best is None or score > best[0]:
            m = mat.copy()
            m[:, 2] += [u + x - 30, v + y - 30]
            best = (score, m)
    return best


@torch.no_grad()
def confidence(net, crops):
    return net(fragment.encode(crops))[:, 0].sigmoid().numpy()


def brightness(crops):
    return (crops[:, 18:23, 31:46].max(1) > 46).mean(1)


def cutoff(positive):
    """Keep 99 percent of healthy views facing the expected direction."""
    return float(np.quantile(positive, 0.01))


def align(im, mat, end, length):
    """Adjust the extension's direction from intensity centers along its length."""
    u, v = np.meshgrid(np.arange(length * 2) + end * 2 + 1, np.arange(-4, 5))
    p = cv.remap(
        im,
        (mat[0, 0] * u / 2 + mat[0, 1] * (20 + v / 2) + mat[0, 2]).astype("f"),
        (mat[1, 0] * u / 2 + mat[1, 1] * (20 + v / 2) + mat[1, 2]).astype("f"),
        cv.INTER_LINEAR,
    ).astype("f")
    w = (p - 35).clip(0, 75)
    k = np.arange(3, length * 2 - 4)
    strength = w[:, k].sum(0)
    centers = (v[:, k] * w[:, k]).sum(0) / strength.clip(min=1)
    ix = strength > 25
    if ix.sum() < 5:
        return mat
    slope, offset = np.polyfit(u[0, k][ix] / 2, centers[ix] / 2, 1)
    a = mat.copy()
    a[:, 0] += mat[:, 1] * slope
    a[:, 2] += mat[:, 1] * offset
    return a


def complete(t, full, mat, im, old):
    end = np.flatnonzero(t.sum(0) > 0)[-1]
    length = np.flatnonzero(full.sum(0) > 0)[-1] - end
    if length <= 0:
        return old, old
    adjusted = align(im, mat, end, length)
    raw = cv.warpAffine(full, mat, im.shape[::-1])
    body = cv.warpAffine(t, mat, im.shape[::-1])
    tip = full.copy()
    tip[:, :end] = 0
    tip = cv.warpAffine(tip, adjusted, im.shape[::-1])
    return old | (raw > 0.3), old | (body > 0.3) | (tip > 0.3)

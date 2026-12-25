"""Check for normal landmark appearance inside the predicted vacant cell."""

import cv2 as cv
import numpy as np
import torch
from scipy.spatial.distance import cdist
from torch import nn
from torch.nn import functional as F

from .area_landmarks import thumbnail


def fields(im):
    c = thumbnail(im)
    h, w = c.shape[:2]
    x = np.concatenate(
        [c, cv.blur(c, (3, 3)), cv.blur(c, (7, 7)), cv.blur(c, (15, 15))], 2
    )
    return x.reshape(-1, x.shape[-1]), (
        np.indices((h, w))[::-1].reshape(2, -1).T + 0.5
    ) * np.array(im.shape[1::-1]) / [w, h]


def learn(ims, pts, seed):
    """Train on discovered peaks and background sampled away from every peak."""
    with torch.random.fork_rng(devices=[]):
        return _fit(ims, pts, seed)


def _fit(ims, pts, seed):
    rng = np.random.default_rng(seed)
    pos = []
    neg = []
    for im, p in zip(ims, pts, strict=True):
        f, z = fields(im)
        ds = cdist(z, p)
        pos.extend(f[ds.argmin(0)])
        background = np.flatnonzero(ds.min(1) > 25)
        if not len(background):
            return None
        neg.extend(f[rng.choice(background, len(p) * 4)])
    x = torch.tensor(np.vstack([pos, neg]))
    y = torch.arange(len(x)) < len(pos)
    mu = x.mean(0)
    sd = x.std(0).clamp(min=0.01)
    x = (x - mu) / sd
    torch.manual_seed(seed)
    net = nn.Sequential(
        nn.Linear(x.shape[1], 32),
        nn.SiLU(),
        nn.Linear(32, 16),
        nn.SiLU(),
        nn.Linear(16, 1),
    )
    opt = torch.optim.Adam(net.parameters(), lr=0.01)
    for _ in range(400):
        i = torch.randint(len(x), (256,))
        loss = F.binary_cross_entropy_with_logits(net(x[i]).flatten(), y[i].float())
        opt.zero_grad()
        loss.backward()
        opt.step()

    @torch.no_grad()
    def check(im, pred, visible):
        f, z = fields(im)
        dz = cdist(z, pred)
        close = dz < cdist(z, visible).min(1)[:, None]
        scores = net((torch.tensor(f) - mu) / sd).numpy()
        return np.where(close, scores, -np.inf).max(0)

    return check

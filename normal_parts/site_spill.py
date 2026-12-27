"""Identify localized material transfers between discovered regions."""

import cv2 as cv
import numpy as np
import torch
from torch import nn

from .materials import compartments


def features(im):
    g = cv.cvtColor(im, cv.COLOR_BGR2GRAY).astype("f")
    a = g / 128
    vf = [im.astype("f") / 128, a]
    for w in (3, 7, 15):
        vf.append(abs(a - cv.blur(a, (w, w))) * 5)
    raw = np.dstack(vf)
    return np.concatenate(
        [cv.blur(raw, (k, k))[::4, ::4] for k in (7, 17, 31)], axis=-1
    )


def train_classifier(train, parts, seed):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    def sample(im):
        v = features(im)
        return [
            v[m[::4, ::4]][rng.integers(m[::4, ::4].sum(), size=160)] for m in parts
        ]

    x = torch.from_numpy(np.stack([sample(im) for im in train[::3]]))
    mu = x.mean((0, 1, 2))
    std = x.std((0, 1, 2)).clamp_min(0.01)
    x = ((x - mu) / std).permute(1, 0, 2, 3).reshape(len(parts), -1, x.shape[-1])
    net = nn.Sequential(
        nn.Linear(x.shape[-1], 32),
        nn.SiLU(),
        nn.Linear(32, 16),
        nn.SiLU(),
        nn.Linear(16, len(parts)),
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.006)
    for _ in range(450):
        y = torch.randint(len(parts), (512,))
        z = x[y, torch.randint(x.shape[1], (512,))]
        loss = nn.functional.cross_entropy(net(z), y)
        opt.zero_grad()
        loss.backward()
        opt.step()

    @torch.no_grad()
    def pred(im):
        return net((torch.from_numpy(features(im)) - mu) / std).softmax(-1).numpy()

    return pred


def misplacement(pred, im, parts):
    prob = pred(im)
    return np.stack([(1 - prob[:, :, i]) * m[::4, ::4] for i, m in enumerate(parts)])


def peaks(maps):
    return np.array([cv.blur(z, (9, 9)).max() for z in maps])


def propose(fields, limits, shape, mode="consensus"):
    if mode not in ("consensus", "either"):
        raise ValueError("Unknown agreement policy")
    votes = np.stack(
        [peaks(maps) > limit for maps, limit in zip(fields, limits, strict=True)]
    )
    flags = votes.all(0) if mode == "consensus" else votes.any(0)
    if flags.sum() != 1:
        return None
    i = int(flags.argmax())
    z = np.mean([maps[i] for maps in fields], axis=0)
    return cv.resize(cv.blur(z, (5, 5)), shape[::-1]) > 0.5


def learn(train, val, seeds=(42, 7)):
    _, parts = compartments(train)
    if len(parts) < 2:
        return None
    with torch.random.fork_rng(devices=[]):
        models = [train_classifier(train, parts, s) for s in seeds]
    limits = [
        np.stack(
            [
                peaks(misplacement(fn, im, parts))
                for source in (train, val)
                for im in source
            ]
        ).max(0)
        for fn in models
    ]

    def proposals(im):
        fields = [misplacement(fn, im, parts) for fn in models]
        return {
            mode: propose(fields, limits, im.shape[:2], mode)
            for mode in ("either", "consensus")
        }

    return proposals


def local(area, radius):
    return 0 < area <= np.pi * radius**2


def refine(proposals, im, previous, inventory):
    """Only revise a warning within the scale learned by the center detector."""
    if proposals is None or inventory is None or not previous.any():
        return previous
    mask = proposals(im)["consensus"]
    return (
        mask if mask is not None and local(mask.sum(), inventory.radius) else previous
    )

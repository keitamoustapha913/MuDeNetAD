"""Split unordered sets into roles only while counts recur on healthy sets."""

import cv2 as cv
import numpy as np
import torch
from torch import nn

from . import extent_sets as ext
from . import length_completion as lc
from . import mobile_counts as mc
from .mobile_spectrum import margins
from .mobile_surround import accessible
from .motif_space import gray
from .shared_balance import dent, excessmask, itcode


@torch.random.fork_rng(devices=[])
def partition(x, k, seed):
    torch.manual_seed(seed)
    x = torch.tensor(x, dtype=torch.float32)
    mean = x.mean((0, 1))
    std = x.std((0, 1)).clamp_min(0.001)
    x = (x - mean) / std
    net = nn.Sequential(
        nn.Linear(len(mean), 48), nn.SiLU(), nn.Linear(48, k), nn.Softmax(-1)
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.015)
    # Favor distinct item codes but penalize variation of their summed counts.
    for _ in range(350):
        y = net(x + torch.randn_like(x) * 0.05)
        loss = y.sum(1).var(0).sum() - 0.5 * y.flatten(0, 1).var(0).sum()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net, mean, std


@torch.no_grad()
def probs(model, x):
    net, mean, std = model
    return net((torch.tensor(x, dtype=torch.float32) - mean) / std).numpy()


def grow(x, v, seed):
    n = x.shape[1]
    if n < 2:
        return n
    # A child gets its own normalization so coarse differences cannot dominate.
    model = partition(x, 2, seed)
    a, b = probs(model, x), probs(model, v)
    y, z = a.argmax(-1), b.argmax(-1)
    counts = np.r_[y.sum(1), z.sum(1)]
    if counts.min() != counts.max() or counts[0] in (0, n):
        return n
    children = [
        grow(
            x[y == i].reshape(len(x), -1, x.shape[-1]),
            v[z == i].reshape(len(v), -1, v.shape[-1]),
            seed,
        )
        for i in [0, 1]
    ]
    return model, float(a.max(-1).min()), int(counts[0]), children


def leaves(node):
    return (
        [node]
        if isinstance(node, int)
        else [n for child in node[-1] for n in leaves(child)]
    )


def detect(node, x, depth=None, conf=True):
    if isinstance(node, int) or depth == 0:
        return np.zeros(len(x), bool)
    model, limit, total, children = node
    p = probs(model, x)
    if conf and p.max(-1).min() < limit:
        return np.zeros(len(x), bool)
    y = p.argmax(-1)
    if y.sum() != total:
        return y == int(y.sum() > total)
    mask = np.zeros(len(x), bool)
    for i, child in enumerate(children):
        mask[y == i] = detect(
            child, x[y == i], None if depth is None else depth - 1, conf
        )
    return mask


def signature(im, points, scale):
    theta = np.arange(48) * np.pi / 24
    ray = np.stack([np.cos(theta), np.sin(theta)], -1)
    grid = (
        points[:, None, None]
        + np.asarray(scale)[:, None, None, None]
        * np.linspace(0, 2.1, 16)[None, :, None, None]
        * ray
    )
    patch = cv.remap(
        im, grid.reshape(-1, len(theta), 2).astype("f"), None, cv.INTER_LINEAR
    ).reshape(len(points), -1, len(theta))
    return np.c_[patch.mean(2), patch.std(2), scale]


def recurring_lengths(rows):
    sizes = lc.discover_sizes(rows)
    if sizes is None:
        return None
    counts = np.bincount([len(lc.groups(r, sizes)) for r in rows])
    count = int(counts.argmax())
    if not count or counts[count] <= len(rows) / 2:
        return None
    return sizes, count


def parts(im, spec, lengths):
    small = mc.gray_image(im)
    points = mc.candidates(small, spec)
    if len(points) != spec[4]:
        return None
    scale = [spec[3]] * len(points)
    if lengths is not None:
        sizes, count = lengths
        r = ext.proposals(im)
        group = lc.groups(r, sizes)
        if len(group) != count:
            return None
        for _, ii in group:
            points = np.vstack([points, np.median(r[ii, 2:4], axis=0) * 0.5])
            scale.append(np.median(r[ii, 0]) * 0.25)
    return signature(small, points, scale)


def complete(images, spec, lengths):
    records = [s for im in images if (s := parts(im, spec, lengths)) is not None]
    return np.stack(records) if len(records) >= max(8, len(images) / 2) else None


def fit_sets(x, v, seed, control):
    tree = grow(x, v, seed)
    if control:
        shuffled = (
            np.random.default_rng(seed)
            .permutation(x.reshape(-1, x.shape[-1]))
            .reshape(x.shape)
        )
        other = grow(shuffled, v, seed)
        flat = partition(x, x.shape[1], seed)
        flat_votes = probs(flat, v).argmax(-1)
        print(
            seed,
            len(x),
            len(v),
            "roles",
            leaves(tree),
            "shuffled",
            leaves(other),
            "flat groups used",
            len(np.unique(flat_votes)),
            flush=True,
        )
    return tree


class Roles:
    @classmethod
    def learn(cls, train, valid, seed, *, control=False):
        if not len(train) or not len(valid):
            return None
        self = cls()
        self.fixed = []
        self.mobile = None
        for cell, params, bank, val in dent.banks(train, valid):
            x, v = [itcode(b).reshape(-1, params[0], 8) for b in (bank, val)]
            tree = fit_sets(x, v, seed, control)
            if not isinstance(tree, int):
                self.fixed.append((cell, params, tree))
        lengths = recurring_lengths([ext.proposals(im) for im in train[::3]])
        if lengths is not None:
            a = np.stack([mc.gray_image(im) for im in train])
            spec = mc.discover(a[:64])
            if spec[0] >= 0.6:
                x, v = [complete(b, spec, lengths) for b in (train, valid)]
                if x is not None and v is not None:
                    tree = fit_sets(x, v, seed, control)
                    margin = margins(
                        a, [gray(im) for im in train], spec, radius_scale=2
                    )
                    if not isinstance(tree, int) and margin is not None:
                        self.mobile = (spec, lengths, tree, margin)
        return self if self.fixed or self.mobile else None

    def observations(self, image):
        for cell, params, tree in self.fixed:
            bank, frames = dent.items.crops(image[None], cell, params)
            if np.isfinite(frames).all():
                yield tree, itcode(bank), (frames[0], cell)
        if self.mobile is not None:
            spec, lengths, tree, _ = self.mobile
            x = parts(image, spec, lengths)
            if x is not None:
                yield tree, x, None

    def options(self, image):
        masks = {}
        for tree, x, region in self.observations(image):
            for name, depth, conf in [
                ("single", 1, True),
                ("unchecked", None, False),
                ("nested", None, True),
            ]:
                selected = detect(tree, x, depth, conf)
                if not selected.any():
                    continue
                if region is None:
                    mask = accessible(gray(image), self.mobile[-1])
                else:
                    frames, cell = region
                    mask = excessmask(image, frames, selected, cell)
                masks[name] = masks.get(name, False) | mask
        yield from masks.items()


class RolesReview:
    def __init__(self, prior, model):
        self.prior, self.model = prior, model

    @classmethod
    def learn(cls, train, valid, seed):
        from .shared_injury import InjuryReview

        return cls(
            InjuryReview.learn(train, valid, seed), Roles.learn(train, valid, seed)
        )

    def predict(self, image):
        prior = self.prior.predict(image)
        if prior.any() or self.model is None:
            return prior
        return dict(self.model.options(image)).get("nested", prior)

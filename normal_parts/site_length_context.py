"""Check learned length identities before localizing unexpected surface texture."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch
from scipy.spatial import cKDTree
from torch import nn

from . import site_pair_identity as identity
from .data import read
from .site_compact_core import Interior
from .site_outer_match import reduced

POLICIES = ("paired_views", "tips", "surface", "opening")


def profile(image, part, sizes, width):
    _, _, x, y, angle, _ = part
    strip = identity.rotated_crop(
        image,
        x,
        y,
        angle,
        np.linspace(0, max(sizes) + width, 64),
        np.linspace(-width, width, 17),
    ).astype("f")
    center = strip[6:11].mean(0)
    contrast = center - strip[[0, 1, -1, -2]].mean(0)
    features = np.r_[center, contrast, strip[5:12].std(0)]
    return features.reshape(3, 16, 4).mean(-1).ravel() / 128 - 0.5


def label_at_center(mask, part):
    _, _, x, y, angle, length = part
    a = np.deg2rad(angle)
    u, v = np.rint([x + np.cos(a) * length / 2, y + np.sin(a) * length / 2]).astype(int)
    return mask[v, u] if 0 <= u < mask.shape[1] and 0 <= v < mask.shape[0] else 0


@torch.random.fork_rng(devices=[])
def classifier(images, pairs, masks, sizes, width, seed):
    examples = [
        (profile(im, p, sizes, width), label - 1)
        for im, pair, mask in zip(images, pairs, masks, strict=True)
        for p in pair
        if (label := label_at_center(mask, p))
    ]
    if len({y for _, y in examples}) < 2:
        return None
    x = torch.from_numpy(np.stack([z for z, _ in examples]))
    y = torch.tensor([int(t) for _, t in examples], dtype=torch.float32)
    torch.manual_seed(seed)
    net = nn.Sequential(nn.Linear(x.size(-1), 32), nn.SiLU(), nn.Linear(32, 1))
    opt = torch.optim.AdamW(net.parameters(), lr=0.01)
    for _ in range(250):
        ids = torch.randint(len(x), (64,))
        loss = nn.functional.binary_cross_entropy_with_logits(
            net(x[ids]).flatten(), y[ids]
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval()


def texture(image, part, sizes, width):
    """Sample only the span shared by both normal length classes."""
    _, _, x, y, angle, _ = part
    strip = identity.rotated_crop(
        image,
        2 * x + 0.5,
        2 * y + 0.5,
        angle,
        np.arange(2 * min(sizes) - 2),
        np.arange(-width // 2, width // 2 + 1),
    ).astype("f")
    patches = np.lib.stride_tricks.sliding_window_view(strip, width, axis=1)[:, ::4]
    gray = patches.mean(2)
    avg = patches.mean((0, 3))
    power = abs(np.fft.rfft(gray, axis=2))[:, :, 1:] / width
    return np.c_[
        avg.mean(1) / 20,
        (avg - avg.mean(1, keepdims=True)) / 3,
        gray.std((0, 2)) / 10,
        gray.std(2).mean(0) / 10,
        power.max(2).mean(0) / 6,
        power.mean(0) / 5,
    ]


def references(bank):
    return [
        cKDTree(bank[:, :, max(0, j - 1) : j + 2].reshape(-1, bank.shape[-1]))
        for j in range(bank.shape[2])
    ]


def distances(trees, features):
    return np.stack(
        [
            tree.query(features[..., j, :], k=3)[0][..., 2]
            for j, tree in enumerate(trees)
        ],
        -1,
    )


def outline(shape, part, scores, limit, width):
    _, _, x, y, angle, _ = part
    a = np.deg2rad(angle)
    mask = np.zeros(shape, "B")
    for pos in np.flatnonzero(scores > limit) * 4 + width / 2:
        center = np.array([2 * x + 0.5, 2 * y + 0.5]) + pos * np.array(
            [np.cos(a), np.sin(a)]
        )
        box = cv.boxPoints((center.tolist(), (4, width * 4 / 3), float(angle)))
        cv.fillConvexPoly(mask, np.rint(box).astype(int), 1)
    return mask > 0


@dataclass
class Review:
    sizes: list
    width: int
    net: nn.Module
    trees: list
    limit: float
    core: Interior | None
    count: int
    radius: int

    @classmethod
    def learn(cls, train, valid, data, sizes, fields, compact, pattern, seed):
        _, masks = data
        if len(train) < 3 or not len(valid) or len(sizes) != 2:
            return None
        width = identity.width_from_masks(masks)
        if width > 2 * min(sizes) - 2:
            return None
        small = [reduced(im) for im in train]
        templates = identity.learn_templates(small, masks, sizes, width)
        labels = np.stack([masks == 1, masks == 2], axis=1).astype("f")
        pairs = identity.describe(small, labels, templates, sizes, width)[2]
        net = classifier(small, pairs, masks, sizes, width, seed)
        if net is None:
            return None

        def sample(images, parts):
            return np.stack(
                [
                    [texture(im, p, sizes, width) for p in pair]
                    for im, pair in zip(images, parts, strict=True)
                ]
            )

        trees = references(sample(train, pairs))
        aligned = identity.describe(
            [reduced(im) for im in valid], fields, templates, sizes, width
        )[2]
        d = distances(trees, sample(valid, aligned))
        median = np.median(d)
        limit = median + 6 * np.median(abs(d - median))
        t, k = pattern[:2]
        core = Interior.fit(compact[0], compact[1], k, seed)
        return cls(sizes, width, net, trees, limit, core, k, len(t) // 2)

    @torch.no_grad()
    def predict(self, image, pair, points, patches, alarm):
        small = reduced(image)
        x = np.stack([profile(small, p, self.sizes, self.width) for p in pair])
        delta = abs(float(self.net(torch.from_numpy(x)).sigmoid().sum()) - 1)
        if alarm and delta > 0.95:
            tips = identity.endmask(small, pair, self.sizes, self.width)
            mask = (
                cv.resize(tips, image.shape[1::-1], interpolation=cv.INTER_NEAREST) > 0
            )
            return (mask,) * 3 if mask.any() else (None,) * 3
        if delta >= 0.25:
            return (None,) * 3
        if pair[:, :2].max(1).min() > 0.6:
            d = distances(
                self.trees,
                np.stack([texture(image, p, self.sizes, self.width) for p in pair]),
            )
            j = d.mean(1).argmax()
            if d[j].mean() > self.limit:
                mask = outline(image.shape[:2], pair[j], d[j], self.limit, self.width)
                if mask.any():
                    return None, mask, mask
        if self.core is not None:
            present, error = self.core.scores(patches[: self.count])
            j = np.argmax(np.where(present > 0, error, -np.inf))
            if present[j] > 0 and error[j] > self.core.limit / 2:
                mask = np.zeros(image.shape[:2], "B")
                cv.circle(mask, np.rint(points[j, 1:]).astype(int), self.radius, 1, -1)
                return None, None, mask > 0
        return (None,) * 3


def inspect(root, paths, evidence, context, areas, seed):
    pattern, rows, lengths = evidence
    data, sizes, fields, compact, parts = context
    files = sorted(root.glob("train/good/*.png"))
    train = [read(files[i]) for i in data[0]]
    valid = [read(p) for p in sorted(root.glob("validation/good/*.png"))]
    model = Review.learn(train, valid, data, sizes, fields, compact, pattern, seed)
    if model is None:
        return None
    return (
        model.predict(read(path), pair, row, patch, bool(area))
        if not area or area == length
        else (None,) * 3
        for path, pair, row, patch, area, length in zip(
            paths, parts, rows, compact[2], areas, lengths, strict=True
        )
    )

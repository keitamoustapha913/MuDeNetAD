"""Discover repeated role counts for aligned mobile items without specifying types."""

import numpy as np
import torch
from torch.nn import functional as F

from moving_balance import fit
from moving_modes import crops, outline


def features(tiles):
    x = torch.from_numpy(tiles)
    z = F.avg_pool2d(x.flatten(0, 1)[:, None], 2)
    return ((z + z.flip(-2)) / 2).reshape(*x.shape[:2], -1)


def samples(space, count, images):
    pairs = []
    for im in images:
        parts = space.extract(im)[1][:count]
        if len(parts) == count:
            pairs.append((im, parts))
    if count < 2 or len(pairs) < 2:
        return None
    shapes = np.array([[p[1:3] for p in parts] for _, parts in pairs])
    span = float(np.quantile(shapes[:, :, 0], 0.75))
    x = features(np.stack([crops(im, parts, span) for im, parts in pairs]))
    return span, x, shapes


def inventory(ids, width):
    counts = F.one_hot(ids, width).sum(1)
    groups, n = torch.unique(counts, dim=0, return_counts=True)
    return groups[n.argmax()].numpy(), int(n.max())


class Roles:
    @torch.no_grad()
    def configure(self, x, shapes):
        weights = self.net.assignments(x)
        ids = weights.argmax(2)
        self.expected, self.matches = inventory(ids, weights.shape[-1])
        self.sizes = np.zeros((len(self.expected), 2))
        for i in np.flatnonzero(self.expected):
            self.sizes[i] = np.median(shapes[ids.numpy() == i], axis=0)
        self.enabled = self.matches > len(x) / 2 and (self.expected > 0).sum() > 1

    def __init__(self, data, seed, shuffle=False):
        self.span, x, shapes = data
        self.net = fit(x, seed, control=shuffle)
        self.configure(x, shapes)
        self.limit = 0.0

    @torch.no_grad()
    def measure(self, image, parts):
        empty = np.zeros(image.shape[:2], bool)
        count = int(self.expected.sum())
        if not self.enabled or len(parts) < count:
            return 0.0, empty
        parts = parts[:count]
        x = features(crops(image, parts, self.span)[None])
        weights = self.net.assignments(x)[0]
        ids = weights.argmax(1).numpy()
        if not self.expected[ids].all() or np.array_equal(
            np.bincount(ids, minlength=len(self.expected)), self.expected
        ):
            return 0.0, empty
        gap = weights.topk(2).values
        score = float(
            (gap[:, 0].clamp_min(1e-30).log() - gap[:, 1].clamp_min(1e-30).log()).min()
        )
        return score, outline(
            image.shape[:2], parts, ids + 1, self.expected, *self.sizes.T
        )


class MobileRoles:
    """Optional inventory review using only healthy images to decide eligibility."""

    @classmethod
    def learn(cls, train, valid, seed):
        from moving_inspector import MovingInspector, prepare

        base = prepare(train, valid)
        if base is None:
            return None
        obj = cls()
        obj.inspector = MovingInspector(base, seed)
        dataset = samples(base[0], base[4], train)
        obj.model = Roles(dataset, seed) if dataset else None
        if obj.model:
            obj.model.limit = max(
                obj.model.measure(im, base[0].extract(im)[1])[0] for im in valid
            )
        return obj

    def predict(self, image):
        prior = self.inspector.predict(image)
        if prior.any() or self.model is None or not self.model.enabled:
            return prior
        score, mask = self.model.measure(image, self.inspector.space.extract(image)[1])
        return mask if score > self.model.limit else prior

    def review(self, image, prior):
        proposal = self.predict(image)
        return proposal if proposal.any() else prior

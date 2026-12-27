"""Discover type counts in moving crops using a normal inventory loss."""

import numpy as np
import torch

from .conserved import inputs
from .nested import CountNet
from .object_quantity import ObjectQuantity, align


@torch.no_grad()
def appearances(crops, model):
    net, mu, sd = model
    x = torch.stack([inputs(c, 8) for c in crops])
    code = net((x - mu) / sd)
    grid = code.reshape(len(crops), 8, 8, -1)
    sym = torch.stack([grid.rot90(i, (1, 2)) for i in range(4)]).mean(0)
    sym = (sym + sym.flip(1)) / 2
    return {
        "average": code.mean(1).numpy(),
        "layout": sym[:, :4, :4].flatten(1).numpy(),
    }


def learn_types(train, val, seed):
    # Train several candidate cardinalities. Require stable counts on held goods.
    features = train * 100
    with torch.random.fork_rng(devices=[]):
        for k in range(min(train.shape[1], 6), 1, -1):
            net = CountNet.learn(features, k, seed)
            if net is None:
                continue
            labels, _ = net.identify(val * 100)
            counts = np.eye(k, dtype=int)[labels].sum(1)
            valid = int((counts == net.expected).all(1).sum())
            rng = np.random.default_rng(seed)
            controls = []
            for _ in range(100):
                shuffled = rng.permutation(labels.ravel()).reshape(labels.shape)
                totals = np.eye(k, dtype=int)[shuffled].sum(1)
                controls.append(int((totals == net.expected).all(1).sum()))
            if valid >= 0.95 * len(labels) and valid > max(controls):
                return net, {
                    "expected": net.expected.tolist(),
                    "valid": valid,
                    "total": len(labels),
                    "shuffle_max": max(controls),
                }
    return None, None


class ObjectPartition(ObjectQuantity):
    def __init__(self, search, model, train, val, seed):
        super().__init__(search, model, train, val)

        def collect(images):
            rows = [
                appearances(align(im, search, search.locate(im)[:-1]), model)
                for im in images
            ]
            return {k: np.stack([r[k] for r in rows]) for k in rows[0]}

        a, b = collect(train), collect(val)
        self.types = {}
        for name in a:
            net, report = learn_types(a[name], b[name], seed)
            self.report[name] = report
            if net is not None:
                self.types[name] = net

    def masks(self, im):
        opts = super().masks(im)
        if "short" in opts or "extra" in opts:
            return opts
        peaks = self.search.locate(im)[:-1]
        features = appearances(align(im, self.search, peaks), self.model)
        for name, net in self.types.items():
            labels, margin = net.identify(features[name][None] * 100)
            counts = np.bincount(labels[0], minlength=len(net.expected))
            if not np.array_equal(counts, net.expected):
                opts[name] = self.area
                if margin[0] >= net.limit:
                    opts[name + "_confident"] = self.area
        return opts


class PartitionInspector:
    """Add confident type changes and shortages to the standalone detail inspector."""

    def __init__(self, prior, partition):
        self.prior = prior
        self.partition = partition

    @classmethod
    def learn(cls, prior, train, val, seed):
        from .patch_search import PatchSearch

        search = PatchSearch.learn(train)
        if search is None:
            return cls(prior, None)
        return cls(prior, ObjectPartition(search, prior.vocabulary, train, val, seed))

    def predict(self, im):
        if self.partition is not None:
            options = self.partition.masks(im)
            for key in ("short", "layout_confident"):
                if key in options:
                    return options[key]
        return self.prior.predict(im)

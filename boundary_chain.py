"""Refit the existing review chain and test independent strip expansions."""

import numpy as np
import torch

from boundary_strip import band, bounded, features, learn
from context_rescue import Rescue
from context_weave import WeaveReview
from context_weave_edge import learn as learn_edge
from context_weave_edge import refine
from normal_parts.data import load_normals
from surface_joint import SurfaceJoint

SEEDS = (42, 7, 13, 29)


class Chain:
    def __init__(self, roots, root):
        self.base = SurfaceJoint.fit(roots, root)
        train = load_normals(root / "train/good")
        valid = load_normals(root / "validation/good")
        self.rescue = Rescue.learn(train, valid)
        self.material = [
            WeaveReview.learn(train, valid, pair) for pair in ((42, 7), (13, 29))
        ]
        peers = [r for r in roots if r != root]
        self.edges = [learn_edge(peers, s) for s in (42, 7)]

    def predict(self, image, prior):
        mask = self.base.predict(image, prior)
        if not mask.any():
            return self.rescue.refine(image, mask)
        alternatives = []
        for model in self.material:
            candidate = model.propose(image).get("full")
            if candidate is None:
                return mask
            alternatives.append(candidate)
        return refine(self.edges, image, mask, *alternatives)


@torch.no_grad()
def votes(nets, image, mask):
    if len(nets) != 4:
        raise ValueError("Four strip classifiers required")
    y, x = np.where(band(mask) & ~mask)
    output = np.zeros(mask.shape, dtype="B")
    for start in range(0, len(y), 30000):
        sl = slice(start, start + 30000)
        data = torch.from_numpy(features(image, mask, y[sl], x[sl]))
        flags = [net(data)[:, 0].sigmoid().numpy() > 0.95 for net in nets]
        output[y[sl], x[sl]] = np.array([1, 2, 4, 8], dtype="B") @ np.stack(
            flags
        ).astype("B")
    return output


def fit_strips(roots):
    return [learn(roots[:3], s, False) for s in SEEDS]


def expand(nets, image, mask, minimum=4):
    if minimum not in range(1, 5):
        raise ValueError("Vote minimum outside 1..4")
    if not mask.any():
        return mask
    counts = np.array([i.bit_count() for i in range(16)])
    add = counts[votes(nets, image, mask)] >= minimum
    size = int(mask.sum())
    return mask | add if bounded(size, size + int(add.sum())) else mask


class ExpandedReview:
    """Optional end-to-end review of an existing inspector mask."""

    def __init__(self, roots, root):
        self.chain = Chain(roots, root)
        self.nets = fit_strips(roots)

    def predict(self, image, prior):
        return expand(self.nets, image, self.chain.predict(image, prior), minimum=1)

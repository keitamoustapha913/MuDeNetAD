"""Learn an intact silhouette from normal products on a uniform dark background."""

import cv2 as cv
import numpy as np
import torch
from torch import nn


def gray(image):
    return cv.cvtColor(cv.resize(image, (640, 440)), cv.COLOR_BGR2GRAY)


def threshold(images):
    a = np.stack([cv.resize(g, (160, 110)) for g in images])
    border = np.hstack([a[:, 0], a[:, -1], a[:, :, 0], a[:, :, -1]])
    low, high = np.percentile(border, [1, 99])
    cut = high + 3
    if high - low > 10 or not 0.1 < (a > cut).mean() < 0.9:
        return None
    return cut


def field(mask):
    """Signed distance to the nearest boundary, positive inside."""
    a = cv.resize(mask, (160, 110), interpolation=cv.INTER_NEAREST)
    return (
        cv.distanceTransform(a, cv.DIST_L2, 3)
        - cv.distanceTransform(1 - a, cv.DIST_L2, 3)
    ).clip(-6, 6)


@torch.random.fork_rng(devices=[])
def train(rows, coords, seed, steps=350):
    torch.manual_seed(seed)
    x = torch.from_numpy(rows)
    positions = torch.from_numpy(coords).float()
    width = x.shape[1]
    net = nn.Sequential(
        nn.Linear(width, 32),
        nn.SiLU(),
        nn.Linear(32, 8),
        nn.Linear(8, 32),
        nn.SiLU(),
        nn.Linear(32, width),
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.002)
    for _ in range(steps):
        target = x[torch.randint(len(x), (16,))]
        center = positions[torch.randint(width, (16,))]
        distance = (positions[None] - center[:, None]).square().sum(-1)
        radius = torch.rand(16, 1) * 18
        noisy = target + torch.randn_like(target) * 0.15
        noisy[distance < radius.square()] = -3
        loss = nn.functional.smooth_l1_loss(net(noisy), target)
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval()


class Outline:
    def __init__(self, images, cut, seed):
        self.cut = cut
        fields = np.stack([field(self.mask(g)) for g in images])
        self.center = np.median(fields, 0)
        self.edge = np.abs(self.center) < 5
        rows = fields[:, self.edge] - self.center[self.edge]
        _, s, v = np.linalg.svd(rows, full_matrices=False)
        self.basis = (v[:12].T * s[:12] / len(rows) ** 0.5).copy()
        self.network = train(rows, np.argwhere(self.edge), seed)

    def mask(self, g):
        return (cv.medianBlur(g, 5) > self.cut).astype("B")

    @torch.no_grad()
    def predict(self, mask):
        d = field(mask)[self.edge] - self.center[self.edge]
        a = self.basis
        p = np.zeros_like(d)
        # Iteratively downweight gaps which cannot be explained by normal motion.
        for _ in range(5):
            wt = 1 / (1 + ((d - p) / 1.4) ** 2)
            p = a @ np.linalg.solve((a.T * wt) @ a + np.eye(a.shape[1]), a.T @ (wt * d))
        neural = self.network(torch.from_numpy(d)).numpy()
        for key, delta in [("median", 0), ("linear", p), ("neural", neural)]:
            ref = self.center.copy()
            ref[self.edge] += delta
            yield key, cv.resize(ref, mask.shape[::-1])

    def regions(self, g):
        mask = self.mask(g)
        return {key: gap(mask, ref) for key, ref in self.predict(mask)}

    def calibrate(self, images):
        self.limit = {}
        for g in images:
            for key, (score, _) in self.regions(g).items():
                self.limit[key] = max(self.limit.get(key, 0), score)

    def options(self, g, prior):
        result = dict.fromkeys(
            [*self.limit, *(k + "_margin" for k in self.limit)], prior
        )
        if prior.any():
            return result
        for key, (score, region) in self.regions(g).items():
            if score > self.limit[key]:
                mask = region.astype("B")
                expanded = cv.dilate(
                    mask, cv.getStructuringElement(cv.MORPH_ELLIPSE, (9, 9))
                )
                for name, value in [(key, mask), (key + "_margin", expanded)]:
                    result[name] = (
                        cv.resize(
                            value, prior.shape[::-1], interpolation=cv.INTER_NEAREST
                        )
                        > 0
                    )
        return result


def gap(mask, ref):
    holes = ((mask == 0) & (ref > 0.25)).astype("B")
    n, labels = cv.connectedComponents(holes)
    depth = cv.distanceTransform(holes, cv.DIST_L2, 3)
    weights = ref.clip(0, 3) * depth**1.5
    scores = np.bincount(labels.ravel(), weights=weights.ravel(), minlength=n)
    best = int(scores.argmax())
    return scores[best], (labels == best) & (best != 0)

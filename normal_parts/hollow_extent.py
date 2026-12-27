"""Learn the extent of synthetic depressions from center and neighborhood contrast."""

import cv2 as cv
import numpy as np
import torch
from torch import nn

from .local_hollow import minima
from .spot_context import synthesize


def pixel_features(im, point):
    y, x = point
    r = np.hypot(
        *(
            np.indices(im.shape[:2]).astype("f")
            - np.array(point, dtype="f")[:, None, None]
        )
    )
    a = im.astype("f")
    center = cv.blur(a, (5, 5))[y, x]
    outer = np.median(a[(r >= 15) & (r <= 20)], axis=0)
    colors = [a, cv.blur(a, (7, 7)), cv.blur(a, (13, 13))]
    return np.concatenate(
        [
            r[:, :, None] / 10,
            *[(b - ref) / 50 for b in colors for ref in [outer, center]],
        ],
        axis=2,
    )


def train_extent(train, seed, n=1200):
    rng = np.random.default_rng(seed)
    crops = np.stack(
        [
            train[i, y : y + 41, x : x + 41]
            for i, y, x in rng.integers(
                [len(train), train.shape[1] - 40, train.shape[2] - 40], size=(n, 3)
            )
        ]
    )
    edited, masks = synthesize(crops, seed, return_masks=True)
    inputs = []
    targets = []
    for im, mask in zip(edited, masks, strict=True):
        pts = minima(im)
        if not len(pts):
            continue
        point = pts[np.linalg.norm(pts - 20, axis=1).argmin()]
        if np.linalg.norm(point - 20) > 6:
            continue
        y, x = rng.integers(41, size=(2, 256))
        inputs.append(pixel_features(im, point)[y, x])
        targets.append(mask[y, x])
    if not inputs:
        return None
    data = torch.from_numpy(np.concatenate(inputs)).float()
    truth = torch.from_numpy(np.concatenate(targets)).float()
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        net = nn.Sequential(
            nn.Linear(data.shape[1], 32),
            nn.SiLU(),
            nn.Linear(32, 16),
            nn.SiLU(),
            nn.Linear(16, 1),
        )
        opt = torch.optim.AdamW(net.parameters(), lr=0.005)
        for _ in range(500):
            idx = torch.randint(len(data), (512,))
            z = net(data[idx]).flatten()
            loss = nn.functional.binary_cross_entropy_with_logits(
                z, truth[idx], pos_weight=torch.tensor(3.0)
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
        return net.eval()


@torch.no_grad()
def extent(net, im, point):
    y, x = point
    patch = cv.getRectSubPix(im, (41, 41), (int(x), int(y)))
    f = pixel_features(patch, (20, 20))
    z = net(torch.from_numpy(f).float()).numpy()[:, :, 0]
    _, labels = cv.connectedComponents(np.uint8(z > 0))
    keep = np.unique(labels[18:23, 18:23])
    mask = np.isin(labels, keep[keep != 0])
    out = np.zeros(im.shape[:2], bool)
    rows, cols = np.where(mask)
    rows, cols = rows + y - 20, cols + x - 20
    ok = (rows >= 0) & (cols >= 0) & (rows < len(im)) & (cols < im.shape[1])
    out[rows[ok], cols[ok]] = True
    return out


class ExtentCheck:
    def __init__(self, train, val, seeds=(42, 7, 13, 31)):
        from .local_hollow import Hollow

        self.detector = Hollow.learn(train, val, seeds)
        self.limits = self.detector.limits
        self.nets = {s: train_extent(train, s) for s in [42, 7]}

    def masks(self, im):
        pts = self.detector.proposals(im)
        if "full" not in pts:
            return {}
        return {
            str(k): extent(net, im, pts["full"])
            for k, net in self.nets.items()
            if net is not None
        }


class HollowInspector:
    """Add a learned outline only when the previous stages issued no warning."""

    def __init__(self, prior, detector, net):
        self.prior = prior
        self.detector = detector
        self.net = net

    @property
    def route(self):
        return self.prior.route

    @classmethod
    def learn(cls, train, val, seed):
        from .local_hollow import Hollow
        from .path_shift import ShiftInspector

        return cls(
            ShiftInspector.learn(train, val, seed),
            Hollow.learn(train, val),
            train_extent(train, seed),
        )

    def predict(self, image):
        old = self.prior.predict(image)
        if old.any() or self.net is None:
            return old
        point = self.detector.proposals(image).get("full")
        return old if point is None else extent(self.net, image, point)

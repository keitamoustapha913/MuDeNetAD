"""Recheck shortage warnings with learned centers and a normal appearance template."""

import cv2 as cv
import numpy as np
import torch

from .mobile_parts import gray_grid, ranked, train_centers
from .object_quantity import align


def place(shape, center, patch):
    x, y = np.rint(center).astype(int)
    h, w = patch.shape
    a, b = y - h // 2, x - w // 2
    out = np.zeros(shape, bool)
    sy, sx = max(0, -a), max(0, -b)
    ey, ex = min(h, shape[0] - a), min(w, shape[1] - b)
    if ey > sy and ex > sx:
        out[a + sy : a + ey, b + sx : b + ex] = patch[sy:ey, sx:ex]
    return out


class Presence:
    def __init__(self, search, train, val, seed, augment=True):
        self.search = search
        pts = np.stack([search.locate(im)[:-1, :2] for im in train])
        with torch.random.fork_rng(devices=[]):
            self.net = train_centers(train, pts, seed, augment=augment)
        rows = np.stack([self.locate(im) for im in val])
        self.spare = float(rows[:, -1, 2].max())
        self.weak = float(rows[:, -2, 2].min())
        crops = np.stack(
            [
                cv.cvtColor(p, cv.COLOR_BGR2GRAY)
                for im, row in zip(train, pts, strict=True)
                for p in align(im, search, row)
            ]
        )
        self.template = np.median(crops, axis=0).astype("uint8")
        self.material = cv.threshold(self.template, 0, 255, cv.THRESH_OTSU)[1] > 0
        self.trough = np.quantile(crops, 0.05, axis=0)

    @torch.no_grad()
    def locate(self, im):
        field = self.net(torch.from_numpy(gray_grid(im)[None]))[0].numpy()
        return ranked(
            field, round(1.2 * self.search.outer), self.search.count, im.shape
        )

    def inspect(self, im):
        row = self.locate(im)
        # Match the neural candidates to the confidently located intact parts.
        known = self.search.locate(im)[:-2, :2]
        pool = row[: self.search.count]
        dist = np.linalg.norm(pool[:, None, :2] - known[None], axis=-1).min(1)
        p = pool[dist.argmax()]
        obs = cv.cvtColor(align(im, self.search, [p])[0], cv.COLOR_BGR2GRAY)
        expected = self.material
        missing = expected & (obs < self.trough)
        shape = im.shape[:2]
        masks = {
            k: place(shape, p[:2], m)
            for k, m in [("material", expected), ("missing", missing)]
        }
        return float(row[-2, 2]), masks


class PresenceInspector:
    """Replace a shortage with a local outline only when all centers are supported."""

    def __init__(self, prior, model):
        self.prior = prior
        self.model = model

    @classmethod
    def learn(cls, prior, train, val, seed):
        part = prior.partition
        model = (
            None
            if part is None
            else Presence(part.search, train, val, seed, augment=False)
        )
        return cls(prior, model)

    def predict(self, im):
        if self.model is None:
            return self.prior.predict(im)
        opts = self.prior.partition.masks(im)
        if "short" in opts:
            score, masks = self.model.inspect(im)
            return masks["material"] if score > self.model.spare else opts["short"]
        if "layout_confident" in opts:
            return opts["layout_confident"]
        return self.prior.prior.predict(im)

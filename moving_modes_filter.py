"""Measure whether duplicate warnings have support from typical healthy crops."""

import numpy as np
import torch

from moving_modes import classify, crops, outline, train


def similarity(tiles, template):
    def unit(x):
        y = x.reshape(len(x), -1)
        y = y - y.mean(1, keepdims=True)
        return y / np.maximum(np.linalg.norm(y, axis=1, keepdims=True), 1e-6)

    return unit(tiles) @ unit(template[None])[0]


class MobileReview:
    def __init__(self, data, seed):
        self.space, self.centers, self.expected, self.widths, x, y = data
        self.net = train(x, y, seed)
        self.templates = np.stack(
            [np.median(x[y == k], axis=0) for k in range(1, len(self.centers) + 1)]
        )
        self.limits = np.array(
            [
                np.quantile(similarity(x[y == k], t), [0.01, 0.05, 0.1])
                for k, t in enumerate(self.templates, 1)
            ]
        )

    @torch.no_grad()
    def options(self, image):
        parts = self.space.extract(image)[1]
        hard = classify(parts, self.centers, self.space.radius)
        tiles = crops(image, parts, self.centers.max())

        def draw(label):
            return outline(
                image.shape[:2], parts, label, self.expected, self.centers, self.widths
            )

        if not hard.any():
            return {}
        x = torch.from_numpy(tiles)[:, None]
        pred = ((self.net(x) + self.net(x.flip(-1))) / 2).argmax(1).numpy()
        labels = np.where(pred == hard, hard, 0)
        out = {"agree": draw(labels)}
        out["exchange"] = (
            out["agree"]
            if np.count_nonzero(labels) == self.expected.sum()
            else np.zeros_like(out["agree"])
        )
        if not out["agree"].any():
            return out
        sim = np.zeros(len(parts))
        for k, t in enumerate(self.templates, 1):
            if (labels == k).any():
                sim[labels == k] = similarity(tiles[labels == k], t)
        for i, name in enumerate(("p01", "p05", "p10")):
            valid = sim >= self.limits[labels - 1, i]
            out[name] = draw(np.where(valid, labels, 0))
            out[name + "_extra"] = (
                out[name]
                if np.count_nonzero(labels) > self.expected.sum()
                else out["agree"]
            )
        return out

    def refine(self, image, prior):
        """Keep existing warnings and add only balanced exchanges."""
        if prior.any():
            return prior
        return self.options(image).get("exchange", prior)

"""Estimate a missing attachment from learned texture and a weak landmark."""

from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np
import torch

from .attachment_end import AttachmentEnd
from .mobile_texture import example, train_texture


@dataclass
class AttachmentTransfer:
    detector: object
    net: torch.nn.Module
    end: AttachmentEnd
    radius: float
    limit: float

    @classmethod
    def learn(cls, train, val, detector, types, seed, *, exclude=True):
        if detector is None or detector.count != 2 or types is None:
            return None
        radius = float(getattr(detector, "radius", 3)) * max(train.shape[1:3]) / 96

        def labels(im):
            primary = detector.locate(im)[0][:2, :2]
            compact = (
                types.locate(types.search, types.center, im)[:-1] if exclude else []
            )
            return example(im, primary, compact, radius)

        data = np.stack([labels(im) for im in train])
        with torch.random.fork_rng(devices=[]):
            net = train_texture(data, seed)
        inventory = SimpleNamespace(model=detector, radius=radius)
        end = AttachmentEnd.learn(inventory, net, val)
        if end is None:
            return None
        limit = float(np.quantile([detector.locate(im)[1][1] for im in val], 0.1))
        return cls(detector, net, end, radius, limit)

    def predict(self, image):
        points, scores = self.detector.locate(image)
        if scores[1] > self.limit or scores[0] <= self.limit:
            return None
        return self.end.predict(image, self.net, points, self.radius)

"""Confirm regional novelty with a learned prediction from surrounding pixels."""

import cv2 as cv
import numpy as np

from context_annulus import compare, fit
from context_density import observe
from context_peer import Peer


def accept(total, peaks):
    return total > 1 and len(peaks) == 2 and all(value > 1 for value in peaks)


class Confirm:
    def __init__(self, train, valid, seeds=(42, 7, 13, 29)):
        self.peer = Peer.learn(train, valid, seeds)
        self.valid = valid[..., :5].contiguous()
        bank = train[..., :5].contiguous()
        self.models = [fit(bank, s, 3) for s in seeds[:2]]

    def candidates(self, image):
        view = observe(image)
        for distance, area, _ in self.peer.proposals(view, image.shape[:2]):
            grid = (
                cv.resize(
                    area.astype("B"), view.shape[1::-1], interpolation=cv.INTER_NEAREST
                )
                > 0
            )
            peaks = compare(self.models, self.valid, view[..., :5], grid)[:, 1, 2]
            yield distance, peaks, area

    def predict(self, image, prior):
        if prior.any():
            return prior
        result = np.zeros(image.shape[:2], bool)
        for distance, peaks, area in self.candidates(image):
            if accept(distance[2], peaks):
                result |= area
        return result

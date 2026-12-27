"""Experimental shared logical inspector fitted entirely from healthy images."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
from torch import nn

from .bag_shift import match
from .block_extent import fit, pairs, predict
from .block_joint import joint
from .block_predict import signals
from .grid_context import describe


@dataclass
class Shared:
    alarm: nn.Module
    outline: nn.Module

    @classmethod
    def learn(cls, banks, seed):
        examples = []
        for bank in banks:
            if len(bank) <= 160:
                raise ValueError("Need more than 160 normal reference photos")
            regions, mild, _ = pairs(bank, bank[:0])
            examples.append((regions, mild))
        if not examples:
            raise ValueError("No training examples")
        return cls(
            fit([m for _, m in examples], seed), fit([r for r, _ in examples], seed)
        )


@dataclass
class Reference:
    bank: np.ndarray
    controls: np.ndarray
    validation: np.ndarray

    @classmethod
    def learn(cls, train, val):
        if len(train) <= 160 or len(val) < 2:
            raise ValueError("Insufficient normal examples")
        return cls(train[:-160], train[-160:-96], val)

    def inputs(self, query):
        photos = np.concatenate([self.validation, query])
        x, _ = signals(self.bank, np.concatenate([self.controls, photos]))
        energy = match(self.bank, photos, "center")[0]
        return x[len(self.controls) :], energy, len(self.validation)

    def inspect(self, model, images):
        x, energy, n = self.inputs(np.stack([describe(image) for image in images]))
        return outlines(model, x, energy, n, [im.shape[:2] for im in images])


def outlines(model, x, energy, n, shapes):
    alarm = predict(model.alarm, x).mean((1, 2))
    scores = joint(energy, alarm, n)["either"]
    threshold = max(scores[:n])
    grids = predict(model.outline, x[n:])
    for grid, score, shape in zip(grids, scores[n:], shapes, strict=True):
        if score <= threshold:
            yield np.zeros(shape, bool)
        else:
            yield cv.resize(grid, shape[::-1]) > 0.5 * grid.max()

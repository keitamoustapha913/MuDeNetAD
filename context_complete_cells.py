"""Fit normal-only cell inspection and its secondary reviews for direct inference."""

from context_absence import prepare
from context_absence_guard import ConfirmAbsence
from context_cell_review import ReviewedCells
from context_direction_review import DirectionReview
from context_glare import BrightReview, scales
from context_glare_guard import GuardedBrightness, limits
from context_palette_merge import ColorSupport


class CompleteCells:
    def __init__(self, train, valid, seed, confirmation):
        if seed == confirmation:
            raise ValueError("Choose two different seeds")
        self.seed = seed
        self.shape = train.shape[1:3]
        self.cells = ReviewedCells(train, valid, seed)
        self.color = ColorSupport(train, valid, seed)
        self.direction = DirectionReview(train, valid, (seed, confirmation))
        self.brightness = fit_brightness(train, valid)
        ref, bank = prepare(train)
        self.absence = ConfirmAbsence(ref, bank, valid, seed)

    def inspect(self, image, shape):
        if image.shape[:2] != self.shape:
            raise ValueError("Unexpected frame size")
        mask = self.brightness.predict(image, shape)
        if mask.any():
            return "brightness", mask
        _, mask, _ = self.color.outlines(image, shape)
        if mask.any():
            return "color", mask
        mask = self.cells.predict(image, shape)
        if mask.any():
            return "cells", mask
        mask = self.direction.predict(image, shape, self.seed)
        if mask.any():
            return "direction", mask
        mask = self.absence.predict(image, shape)
        return ("absence" if mask.any() else "clear"), mask

    def predict(self, image, output_shape):
        return self.inspect(image, output_shape)[1]


def fit_brightness(train, valid):
    held = [scales(x) for x in valid]
    normal = [scales(x) for x in train] + held
    thresholds = [limits(normal, i)[0] for i in range(4)]
    return GuardedBrightness(BrightReview(None, held), thresholds)

"""Resolve competing whole-part and interior displacement alarms."""

from copy import copy

import numpy as np

from localization_metrics import BIN

from .data import register
from .frame_rank import FrameRank

METHODS = ("exposed_region", "always_whole", "frame_choice")


class Whole:
    @staticmethod
    def scores(image, positions, motion):
        return 1, 0


def attach(detector, rankers):
    alternative = copy(detector)
    alternative.relative = {}
    for index, motion in detector.relative.items():
        local = copy(motion)
        local.ranker = rankers.get(index)
        alternative.relative[index] = local
    return alternative


def fit(detector, train, seed):
    aligned = register(train)[0]
    rankers = {
        i: FrameRank.learn(aligned, detector.atlases[i - 1].poses, motion, seed)
        for i, motion in detector.relative.items()
    }
    return attach(detector, dict.fromkeys(rankers, Whole())), attach(detector, rankers)


def alternatives(models, image, initial):
    result = {}
    for name, model in zip(METHODS[1:], models, strict=True):
        scores, events = model.predict(image)
        if not any(event.startswith("moved_") for event in events):
            continue
        mask = np.rint(scores * 255) >= BIN
        if not np.array_equal(mask, initial):
            result[name] = mask
    return result


def extend(previous, reviews):
    result = {
        seed: {key: list(v[METHODS[0]]) for key in METHODS}
        for seed, v in previous.items()
    }
    for seed, changes in reviews.items():
        for i, (area, options) in changes.items():
            row = result[seed][METHODS[0]][i]
            if row[2] != area:
                continue
            for key, (n, hits) in options.items():
                result[seed][key][i] = (*row[:2], n, row[3], hits)
    return result

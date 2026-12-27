"""Check for lost print separately from displacement of intact detail."""

import numpy as np

from .area_landmarks import learn_landmarks
from .imprint import Recheck
from .landmark_targets import correspondence
from .site_anchor import alarms, predict, ready, train_bank
from .site_hide import describe


def select(ref, score, ratios, limits, area, local, mode="aligned"):
    if not local:
        return False
    peak = max(row[1] for row in ratios)
    if mode == "empty":
        return not area and peak > 2
    best = max(range(len(ratios)), key=lambda j: limits[str(j)][0])
    if peak <= 2 or (ratios[best][1] <= 2 and peak <= 3):
        return False
    if not area:
        return True
    if mode == "reliable":
        return False
    around, inside, shift, _, _ = score
    if mode != "raw" and alarms(np.vstack((ref, score)), len(ref))[0]:
        return False
    if area < local and mode != "shrink":
        return True
    return (
        around >= ref[:, 0].min()
        and shift <= 2 * ref[:, 2].max()
        and inside < 0.95 * ref[:, 1].min()
    )


def learn(train, val, seed):
    detector = learn_landmarks(train, seed, refine=True)
    if detector is None:
        return None
    points = correspondence(np.stack([detector.locate(im)[0][:-1] for im in train]))
    side = 3 * round(detector.radius * max(train.shape[1:3]) / 96)
    return Recheck.learn(train, val, points, side, seed, rotate=True)


def prepare(train, val, seed):
    batch = np.stack([ready(im) for im in train])
    bank = train_bank(batch, np.stack([describe(im) for im in batch]))
    model = learn(train, val, seed) if bank is not None else None
    if model is not None:

        def scores(images):
            x = np.stack([ready(im) for im in images])
            return predict(bank, x, np.stack([describe(im) for im in x]))[0]

        ref = scores(val)
        return model, ref, scores
    return None


def inspect_detail(train, val, photos, prior, seed, *, correction=None):
    setup = prepare(train, val, seed)
    if setup is not None:
        model, ref, scores = setup
        refine = correction(model, val, ref) if correction else None
    for im, old in zip(photos, prior, strict=True):
        if setup is not None:
            score = scores([im])[0]
            if refine is not None:
                rotated = refine(im, score)
                if rotated is not None:
                    yield rotated
                    continue
            ratios, mask = model.predict(im)
            if select(ref, score, ratios, model.limits, old.sum(), mask.sum()):
                yield mask
                continue
        yield old


def inspect(train, val, photos, prior, seed):
    return inspect_detail(train, val, photos, prior, seed)

"""Recover incomplete or inconsistent length inventories from image evidence."""

from dataclasses import dataclass

from . import extent_sets as ext
from . import length_alignment, length_completion, length_continuity, length_recovery


@dataclass
class Lengths:
    seed: int
    completion: tuple | None
    recovery: tuple | None
    alignment: tuple | None
    continuity: tuple | None

    @classmethod
    def fit(cls, train, valid, seed):
        images = list(train[::3])
        if (
            length_completion.discover_sizes([ext.proposals(im) for im in images])
            is None
        ):
            return None
        validation = list(valid)
        modules = (
            length_completion,
            length_recovery,
            length_alignment,
            length_continuity,
        )
        models = [m.fit_normal(images, validation, (seed,)) for m in modules]
        return cls(seed, *models) if any(m is not None for m in models) else None

    def complete(self, image):
        observe, models, records, sizes, span = self.completion
        view, items = observe(image)
        result = length_completion.infer(
            models[self.seed], view, items, sizes, span, image
        )
        if result is not None:
            scores, masks = result
            limits = records[self.seed]["limits"]
            if scores[1] > limits[1] or scores[2] > limits[2]:
                return masks[-1]
        return None

    def recover(self, image):
        models, records, sizes, span, reference = self.recovery
        model, detector = models[self.seed]
        view = length_recovery.short.observe(image, min(sizes))
        score, z = length_recovery.measure(view, detector, span)
        limit = records[self.seed]["limit"]
        if score <= limit:
            return None
        result = length_recovery.masks(
            image, ext.proposals(image), view, z, model, sizes, span, limit, reference
        )
        return None if result is None else result[-1][-1]

    def predict(self, image, prior):
        for fitted, check in (
            (self.completion, self.complete),
            (self.recovery, self.recover),
        ):
            if fitted is not None and not prior.any():
                mask = check(image)
                if mask is not None:
                    prior = mask
        if self.alignment is None and (self.continuity is None or prior.any()):
            return prior
        rows = ext.proposals(image, min_ratio=1.65)
        if self.alignment is not None:
            evaluate, limits, _ = self.alignment
            key = str(self.seed)
            result = evaluate(image, rows).get(key)
            if result is not None:
                scores, mask = result
                if scores[-1] > limits[key][-1] and 3 * prior.sum() < 2 * mask.sum():
                    prior = mask
        if self.continuity is not None and not prior.any():
            evaluate, limits, _, sizes, labels, targets, span = self.continuity
            result = evaluate(image, rows)
            if result is not None and result[0] > limits[-1]:
                return length_alignment.render(
                    result[-1], sizes, labels, targets, span, prior.shape
                )
        return prior

"""Condition surface warnings on roles discovered from healthy item sets."""

from dataclasses import dataclass

import numpy as np

from .shared_balance import balance, itcode, votes
from .shared_injury import calibration, dent, dep, mix, peak, peel


def roles(model, bank, count):
    return (votes(model, itcode(bank), count).ravel() > 0.5).astype(int)


def limits(scores, labels):
    peaks = peak(scores[:, None])
    return np.array([peaks[labels == j].max() for j in (0, 1)])


def residual(scores, labels, thresholds):
    return scores - thresholds[labels, None, None]


def accepted(scores, labels, thresholds):
    # Compare before subtracting. A second spatial average after subtraction
    # can otherwise turn a validation tie into a tiny positive response.
    return (peak(scores[:, None]) > thresholds[labels]).any()


def specialist_fields(nets, bank, labels):
    out = np.empty((len(bank), 48, 48), "f")
    for j, net in enumerate(nets):
        take = labels == j
        if take.any():
            out[take] = dep.fields(net, bank[take], 1)[:, 0]
    return out


@dataclass
class Group:
    cell: np.ndarray
    params: tuple
    model: tuple
    experts: list
    special: np.ndarray
    drops: np.ndarray

    @classmethod
    def learn(cls, cell, params, bank, val, seed):
        count = params[0]
        model = balance(itcode(bank), count, seed)
        train_labels = roles(model, bank, count)
        valid_labels = roles(model, val, count)
        totals = np.concatenate(
            [a.reshape(-1, count).sum(1) for a in (train_labels, valid_labels)]
        )
        if not 0 < totals[0] < count or not np.all(totals == totals[0]):
            return None
        experts = [
            dep.injury.fit(bank[train_labels == j], seed, steps=500, corrupt=mix)
            for j in (0, 1)
        ]
        special = limits(specialist_fields(experts, val, valid_labels), valid_labels)
        drops = np.array(
            [
                calibration(net, val[valid_labels == j], seed).argmax() + 1
                for j, net in enumerate(experts)
            ]
        )
        return cls(cell, params, model, experts, special, drops)

    def options(self, image):
        bank, frames = dent.items.crops(image[None], self.cell, self.params)
        if not np.isfinite(frames).all():
            return
        labels = roles(self.model, bank, self.params[0])
        b = specialist_fields(self.experts, bank, labels)
        separate = residual(b, labels, self.special)
        _, (obj, _, _) = dep.injury.strongest(separate)
        for key, row, extent in [
            ("global", b - self.special.max(), 4),
            ("fixed", separate, 4),
            ("special", separate, self.drops[labels[obj]]),
        ]:
            threshold = (
                np.full_like(self.special, self.special.max())
                if key == "global"
                else self.special
            )
            if not accepted(b, labels, threshold):
                continue
            mask = peel.project(row, frames[0], 0, extent, image.shape[:2])
            if mask.any():
                yield key, mask


@dataclass
class Specialist:
    models: list

    @classmethod
    def learn(cls, train, valid, seed):
        if not len(train) or not len(valid):
            return None
        groups = [
            g
            for args in dent.banks(train, valid)
            if (g := Group.learn(*args, seed)) is not None
        ]
        return cls(groups) if groups else None

    def options(self, image):
        masks = {}
        for group in self.models:
            for key, mask in group.options(image):
                masks[key] = mask | masks.get(key, False)
        yield from masks.items()


@dataclass
class SpecialistReview:
    prior: object
    model: Specialist | None

    @classmethod
    def learn(cls, train, valid, seed):
        from .shared_surplus import SurplusReview

        return cls(
            SurplusReview.learn(train, valid, seed),
            Specialist.learn(train, valid, seed),
        )

    def predict(self, image):
        prior = self.prior.predict(image)
        if prior.any() or self.model is None:
            return prior
        return dict(self.model.options(image)).get("special", prior)

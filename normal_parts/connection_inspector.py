"""Recheck broad predictions using learned relationships and endpoint appearance."""

from dataclasses import dataclass

import numpy as np

from .connection_extent import calibrate, extent, masks
from .connection_witness import Witness
from .fragment_inspector import FragmentInspector
from .strand import StrandInspector


def decision(
    area,
    scores,
    shape,
    limits,
    bounds,
    *,
    quantile=2,
    fraction=1 / 3,
    clear=True,
    trim=True,
    expand=True,
):
    if not area or scores is None or shape is None:
        return None
    depth, ratio, larger = shape
    typical = limits["area"]
    cutoffs = np.asarray(limits["quantiles"])
    values = np.asarray(scores[:3])
    if (
        clear
        and area > fraction * typical
        and depth <= bounds[0]
        and (values <= cutoffs[quantile]).all()
    ):
        return "clear"
    if trim and area > typical / 2 and (values[1:] > cutoffs[-1, 1:]).all():
        return f"{scores[3]}_1.0"
    if (
        expand
        and ratio > bounds[1]
        and larger == scores[3]
        and values[0] <= cutoffs[quantile, 0]
        and (values[1:] > cutoffs[3, 1:]).all()
    ):
        return f"{larger}_1.0"
    return None


@dataclass
class ConnectionInspector:
    prior: FragmentInspector
    witness: Witness | None
    bounds: object = None

    @property
    def route(self):
        return self.prior.route

    @classmethod
    def learn(cls, train, val, seed):
        prior = FragmentInspector.learn(train, val, seed)
        stage = prior
        while not isinstance(stage, StrandInspector):
            stage = stage.prior
        witness = Witness.learn(train, val, stage.strand, seed)
        if witness is None:
            return cls(prior, None)
        bounds = np.maximum(
            *[calibrate(ims, witness.layout, witness.turn) for ims in (train, val)]
        )
        return cls(prior, witness, bounds)

    def predict(self, image):
        previous = self.prior.predict(image)
        model = self.witness
        if model is None or not previous.any():
            return previous
        im = np.ascontiguousarray(np.rot90(image, model.turn))
        key = decision(
            previous.sum(),
            model.scores(image),
            extent(im, model.layout),
            model.limits,
            self.bounds,
        )
        if key == "clear":
            return np.zeros_like(previous)
        if key is not None:
            return np.rot90(masks(im, model.layout)[key], -model.turn)
        return previous

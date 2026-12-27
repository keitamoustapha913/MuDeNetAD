"""Choose spatial, stationary or mobile inspection from healthy references alone."""

from dataclasses import dataclass

import numpy as np

from .block_inspect import Reference, Shared
from .grid_context import describe
from .mobile_set import MobileSet
from .peak_set import discover, gradient, scan
from .site_frame import Trellis
from .site_frame import learn as learn_frame
from .site_mass import learn
from .site_recount import Recount
from .site_set import Occupancy, sites
from .site_zoom import discover_scale


def candidate(separation, agreement, stable):
    if separation <= 1 or agreement < 0.95:
        return "spatial"
    return "stationary" if stable >= 0.95 else "mobile"


def original_route(train, val):
    pop = discover(train[::12])
    if pop.separation <= 1:
        return "spatial", pop, None
    k = pop.count

    def peaks(images):
        return np.stack([scan(gradient(im), pop.radius, k + 1) for im in images])

    a, b = peaks(train), peaks(val)
    agreement = np.mean((b[..., 0] > pop.cutoff).sum(1) == k)
    centers, stable, _ = sites(a[:, :k, 1:], b[:, :k, 1:], pop.radius)
    return candidate(pop.separation, agreement, stable), pop, centers


def peaks_at(images, radius, count=21):
    return np.stack([scan(gradient(im), radius, count) for im in images])


def discover_route(train, val):
    """Learn repeated counts, per-photo consistency and site separation."""
    accepted, pop = discover_scale(train)
    if not accepted:
        return "spatial", pop, None
    rows = peaks_at(train, pop.radius, 23)
    model = Recount.learn(rows)
    if model.k != pop.count:
        return "spatial", pop, None
    return model.resolve(pop, rows, peaks_at(val, pop.radius, 23))


def bank(images):
    return np.stack([describe(im) for im in images])


@dataclass
class Inspector:
    shared: Shared
    model: Reference | MobileSet | Occupancy
    frame: Trellis | None = None

    @classmethod
    def learn(cls, shared, train, val, seed):
        mode, pop, centers = discover_route(train, val)
        if mode == "stationary":
            model = learn(np.asarray(train), centers, seed, True, True)
            if np.mean([np.all(model.predict(im)[0] == 1) for im in val]) >= 0.95:
                return cls(shared, model, learn_frame(train, val, centers, seed))
        if mode == "mobile":
            model = MobileSet.learn(train, val, pop, seed)
            if model is not None:
                return cls(shared, model)
        return cls(shared, Reference.learn(bank(train), bank(val)))

    def inspect(self, images):
        if isinstance(self.model, Reference):
            yield from self.model.inspect(self.shared, images)
        elif isinstance(self.model, Occupancy):
            for im in images:
                mask = self.model.predict(im)[2]
                yield self.frame.predict(im, mask) if self.frame is not None else mask
        else:
            for im in images:
                yield self.model.inspect(im)[1]

"""Learn the stationary template and its normal areas using shared center estimates."""

from dataclasses import dataclass

import numpy as np
import torch

from .landmark_support import field
from .mass_count import classify
from .peak_set import Population
from .site_beacon import crops, fit, locate
from .site_mass import learn
from .site_pose import Pose, align
from .site_pose import fit as fit_pose
from .site_route import discover_route, peaks_at
from .site_set import Occupancy, correspond, measure, site_centers


def groups(collections, *, stable=False):
    """Choose the original or order-independent training targets after routing."""
    for key, train, val in collections:
        mode, pop, sites = discover_route(train, val)
        if mode != "spatial":
            if stable:
                from .site_stable import targets

                points = targets(train, pop)
            else:
                points = peaks_at(train, pop.radius, pop.count)[:, :, 1:]
            yield key, train, pop, sites, points, mode


def shared(groups, seed):
    return fit(
        [crops(train, p, pop.radius, seed) for _, train, pop, _, p, _ in groups], seed
    )


def observation(pose, model, image, points):
    row = np.pad(points, ((0, 0), (1, 0)))
    m = pose.matrix(pose.locations([row])[0])
    occ = align(model, m)
    active = field(occ.table, image) > 0.5
    return occ, active, measure(occ.labels, active) / occ.typical


def render(occ, active, ratios, expected):
    return occ.outline(active, classify(occ.net, ratios / expected))


@dataclass
class Layout:
    net: torch.nn.Module
    pop: Population
    pose: Pose
    model: Occupancy
    expected: np.ndarray

    @classmethod
    def learn(cls, train, pop, sites, net, seed, *, recenter=True):
        points = locate(net, train, pop)
        if recenter:
            # Keep the original site order for comparisons between fits.
            sites = correspond(sites, site_centers(points))
        with torch.random.fork_rng(devices=[]):
            pose = Pose(
                sites,
                pop.radius,
                *fit_pose(sites, np.pad(points, ((0, 0), (0, 0), (1, 0))), seed),
            )
        model = learn(train, sites, seed, True, True)
        ratios = np.stack(
            [
                observation(pose, model, im, p)[2]
                for im, p in zip(train, points, strict=True)
            ]
        )
        expected = ratios.mean(0)
        if not np.all(np.isfinite(expected) & (expected > 0)):
            raise ValueError("No healthy support for a site")
        return cls(net, pop, pose, model, expected)

    def predict(self, im):
        p = locate(self.net, [im], self.pop)[0]
        return render(*observation(self.pose, self.model, im, p), self.expected)

    def refine(self, im, prior, previous):
        """Revisit warnings still attributed to the original alignment stage."""
        if not prior.any() or previous.sum() != prior.sum():
            return prior
        new = self.predict(im)
        return new if new.any() else prior

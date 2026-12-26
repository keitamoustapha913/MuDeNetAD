"""Look for blocked openings only when the mobile inspector has no warning."""

from dataclasses import dataclass

from .opening_evidence import Evidence, limits
from .opening_scan import OpeningScan
from .spatial_tip import SpatialTip


@dataclass
class OpeningInspector:
    prior: SpatialTip
    opening: Evidence | None

    @property
    def route(self):
        return self.prior.route

    @classmethod
    def learn(cls, train, val, seed):
        prior = SpatialTip.learn(train, val, seed)
        if prior.route != "mobile":
            return cls(prior, None)
        net = OpeningScan.learn(train, val, seed, mine=True)
        return cls(prior, None if net is None else Evidence(net, limits(train)))

    def predict(self, image):
        previous = self.prior.predict(image)
        if previous.any() or self.opening is None:
            return previous
        return self.opening.masks(image).get("majority_max", previous)

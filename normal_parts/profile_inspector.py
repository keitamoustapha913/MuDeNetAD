"""Inspect empty predictions and unusually broad warnings on repeated objects."""

from dataclasses import dataclass

from .cut_shape import CutInspector
from .end_profile import Profile
from .part_thickness import Thickness
from .silhouette_inspector import SilhouetteInspector

CHECKS = ("cap_all_2", "rim_all_2", "paired_all_2", "confident_all_2")


@dataclass
class ProfileInspector:
    prior: SilhouetteInspector
    profile: Profile | None = None
    thickness: Thickness | None = None

    @property
    def route(self):
        return self.prior.route

    @classmethod
    def learn(cls, train, val, seed):
        prior = CutInspector.learn(train, val, seed)
        if prior.route != "repeated":
            return cls(prior)
        profile = Profile.learn(train, val)
        if profile is None:
            return cls(prior)
        return cls(prior, profile, Thickness.learn(train, val))

    def predict(self, image):
        previous = self.prior.predict(image)
        if self.profile is None:
            return previous
        if not previous.any():
            candidates = self.profile.masks(image)
            for name in CHECKS:
                if name in candidates and candidates[name].any():
                    return candidates[name]
        elif (
            self.thickness is not None and previous.sum() > 2 * self.profile.anchor.area
        ):
            region = self.thickness.masks(image).get("agreement_0.7")
            if region is not None and (region & previous).sum() > region.sum() / 2:
                return region
        return previous

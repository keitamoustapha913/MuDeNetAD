"""Fit normal-only logical localization without a product identifier."""

from dataclasses import dataclass

import numpy as np

from .area_landmarks import learn_landmarks
from .mobile_scan import fit_scan
from .partial_context import PartialContext
from .patch_origin import PatchOrigin, RegionInventory, combine
from .region_transfer import RegionTransfer
from .registered_structure import predict as registered
from .role_mass import RoleMass
from .stationary import Stationary


@dataclass
class Repeated:
    scan: object
    limit: float
    mass: RoleMass
    limits: dict
    structure: Stationary | None

    @classmethod
    def learn(cls, scan, train, val, rows, seed):
        mass = RoleMass.fit(scan, train, rows["train"], float(rows["radius"]), seed)
        limits = mass.calibrate(val)
        if not limits["learned"] or limits["learned"]["limit"] is None:
            return None
        return cls(
            scan,
            scan.calibrate(val)["spatial"],
            mass,
            limits,
            Stationary.learn(train, val, seed),
        )

    def predict(self, image):
        _, absent = self.scan.masks(image, {"spatial": self.limit})["spatial"]
        extra, roles = self.mass.masks(image, self.limits)["learned"]
        if absent or roles:
            return self.mass.footprints(image, absent, extra)["repeat"]
        if self.structure is not None:
            erased = registered(self.structure, self.scan.frame, image)
            if erased is not None:
                return erased
        return extra


@dataclass
class LogicalScan:
    detector: object
    route: str
    base: object
    repeated: Repeated | None = None
    partial: PartialContext | None = None
    origin: PatchOrigin | None = None
    inventory: RegionInventory | None = None
    transfer: RegionTransfer | None = None

    @classmethod
    def learn(cls, train, val, seed=42, *, rows=None):
        """Cached rows are for replay only. A fresh fit also learns the detector."""
        detector = None
        if rows is None:
            detector = learn_landmarks(train, seed, refine=True)
            if detector is None:
                return cls(None, "abstain", None)
            rows = {"radius": getattr(detector, "radius", 3)}
            for name, images in (("train", train), ("val", val)):
                rows[name] = np.stack(
                    [np.column_stack(detector.locate(im)) for im in images]
                )
        route, base = fit_scan(train, val, rows, seed)
        model = cls(detector, route, base)
        if route != "spatial":
            return model
        if base.code.networks:
            model.partial = PartialContext.learn(base.code, train, val, rows, seed)
            model.route = "partial" if model.partial is not None else "linked"
            return model
        model.repeated = Repeated.learn(base.scan, train, val, rows, seed)
        if model.repeated is not None:
            model.route = "repeated"
            return model
        origin = PatchOrigin.learn(train, val, seed)
        if origin.active:
            model.route = "regions"
            model.origin = origin
            model.inventory = RegionInventory.learn(
                origin, train, val, rows, seed, base.scan.vacancy
            )
            model.transfer = RegionTransfer.learn(
                origin, model.inventory, train, val, seed
            )
        return model

    def predict(self, image, *, row=None):
        if self.base is None:
            return np.zeros(image.shape[:2], bool)
        if self.repeated is not None:
            return self.repeated.predict(image)
        if row is None:
            if self.detector is None:
                raise ValueError("A cached fit requires image landmarks")
            row = np.column_stack(self.detector.locate(image))
        if self.route == "mobile":
            return self.base.masks(image, row)["ranked"]
        prior = self.base.masks(image, row)["path"]
        if self.partial is not None:
            return self.partial.predict(image, row, prior)
        if self.origin is not None:
            prior = combine(self.origin, self.inventory, image, row, prior)["inventory"]
            if self.transfer is not None:
                return self.transfer.masks(image, prior, row, self.inventory)[
                    "consensus"
                ]
        return prior

"""Discover stationary sites, freely moving parts or recurring materials."""

from dataclasses import dataclass

from .site_border_link import BorderLink
from .site_mass_geometry import weights
from .site_material_codes import MaterialCodes
from .site_mobile_material import MobileInventory
from .site_motion_inventory import MotionInventory
from .site_partial_component import PartialComponent
from .site_region_exchange import Exchange
from .site_region_inventory import RegionInventory
from .site_region_local import LocalPatches
from .site_region_patterns import Patterns
from .site_visible_inventory import VisibleInventory


@dataclass
class Inventory:
    model: (
        VisibleInventory
        | MobileInventory
        | MaterialCodes
        | RegionInventory
        | MotionInventory
        | BorderLink
    )

    partial: PartialComponent | None = None

    @classmethod
    def learn(
        cls,
        train,
        validation,
        seed,
        *,
        nested=False,
        patterns=False,
        presence=False,
        link=False,
        motion=False,
        exchange=False,
        local=False,
        partial=False,
    ):
        """Try stable sites, moving parts, materials, paired supports and motion groups."""
        exchange = exchange or local
        patterns = patterns or exchange
        link = link or motion
        table = weights(train, seed)
        layout = VisibleInventory.learn_from_mass(train, validation, seed, table=table)
        if layout is not None:
            return cls(layout)
        mobile, _ = MobileInventory.learn(train, validation, seed, table=table)
        if mobile is not None:
            if presence:
                mobile.fit_checks(train, validation, seed, presence=True)
            if partial:
                return cls(
                    mobile,
                    PartialComponent.learn(mobile.compact, train, validation, seed),
                )
            return cls(mobile)
        materials = MaterialCodes.learn(train, validation, seed)
        if materials is None:
            if link:
                pair = BorderLink.learn(train, validation, seed)
                if pair is not None:
                    return cls(pair)
            if motion:
                moving = MotionInventory.learn(train, validation, seed)
                if moving is not None:
                    return cls(moving)
            return None
        if nested or patterns:
            inventory = RegionInventory.learn(materials, train, validation, seed)
            if inventory is not None:
                if patterns:
                    inventory.patterns = Patterns.learn(
                        inventory.materials.parts, train, validation, seed
                    )
                if exchange:
                    inventory.exchange = Exchange.learn(
                        inventory.materials, train, seed
                    )
                if local and inventory.exchange is not None:
                    inventory.local = LocalPatches.learn(
                        inventory.materials.parts, train, validation
                    )
                return cls(inventory)
        return cls(materials)

    def options(self, image):
        if isinstance(self.model, MobileInventory):
            return self.model.options(image, turns=True)
        if isinstance(self.model, (MaterialCodes, RegionInventory, BorderLink)):
            return self.model.options(image)
        if isinstance(self.model, MotionInventory):
            return {"motion": self.model.predict(image)}
        return {"layout": self.model.predict(image)}

    def predict(self, image):
        if isinstance(self.model, MobileInventory):
            prior = self.model.predict(image, turns=True)
            if self.partial is not None:
                return self.partial.predict(self.model.compact, image, prior)
            return prior
        return self.model.predict(image)

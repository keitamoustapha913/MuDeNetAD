"""Discover stationary sites, freely moving parts or recurring materials."""

from dataclasses import dataclass

from .site_border_link import BorderLink
from .site_mass_geometry import weights
from .site_material_codes import MaterialCodes
from .site_mobile_material import MobileInventory
from .site_region_inventory import RegionInventory
from .site_region_patterns import Patterns
from .site_visible_inventory import VisibleInventory


@dataclass
class Inventory:
    model: (
        VisibleInventory
        | MobileInventory
        | MaterialCodes
        | RegionInventory
        | BorderLink
    )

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
    ):
        """Try stable sites, moving parts, recurring materials and optional paired supports."""
        table = weights(train, seed)
        layout = VisibleInventory.learn_from_mass(train, validation, seed, table=table)
        if layout is not None:
            return cls(layout)
        mobile, _ = MobileInventory.learn(train, validation, seed, table=table)
        if mobile is not None:
            if presence:
                mobile.fit_checks(train, validation, seed, presence=True)
            return cls(mobile)
        materials = MaterialCodes.learn(train, validation, seed)
        if materials is None:
            if link:
                pair = BorderLink.learn(train, validation, seed)
                if pair is not None:
                    return cls(pair)
            return None
        if nested or patterns:
            inventory = RegionInventory.learn(materials, train, validation, seed)
            if inventory is not None:
                if patterns:
                    inventory.patterns = Patterns.learn(
                        inventory.materials.parts, train, validation, seed
                    )
                return cls(inventory)
        return cls(materials)

    def options(self, image):
        if isinstance(self.model, MobileInventory):
            return self.model.options(image, turns=True)
        if isinstance(self.model, (MaterialCodes, RegionInventory, BorderLink)):
            return self.model.options(image)
        return {"layout": self.model.predict(image)}

    def predict(self, image):
        if isinstance(self.model, MobileInventory):
            return self.model.predict(image, turns=True)
        return self.model.predict(image)

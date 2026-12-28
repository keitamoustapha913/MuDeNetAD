"""Discover stationary sites, freely moving parts or recurring materials."""

from dataclasses import dataclass

from .site_mass_geometry import weights
from .site_material_codes import MaterialCodes
from .site_mobile_material import MobileInventory
from .site_visible_inventory import VisibleInventory


@dataclass
class Inventory:
    model: VisibleInventory | MobileInventory | MaterialCodes

    @classmethod
    def learn(cls, train, validation, seed):
        """Try stable sites, moving parts, then recurring materials."""
        table = weights(train, seed)
        layout = VisibleInventory.learn_from_mass(train, validation, seed, table=table)
        if layout is not None:
            return cls(layout)
        mobile, _ = MobileInventory.learn(train, validation, seed, table=table)
        if mobile is not None:
            return cls(mobile)
        materials = MaterialCodes.learn(train, validation, seed)
        return None if materials is None else cls(materials)

    def options(self, image):
        if isinstance(self.model, MobileInventory):
            return self.model.options(image, turns=True)
        if isinstance(self.model, MaterialCodes):
            return self.model.options(image)
        return {"layout": self.model.predict(image)}

    def predict(self, image):
        if isinstance(self.model, MobileInventory):
            return self.model.predict(image, turns=True)
        return self.model.predict(image)

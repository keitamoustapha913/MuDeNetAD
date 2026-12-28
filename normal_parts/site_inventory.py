"""Fit fixed or freely moving inventories from one learned material field."""

from dataclasses import dataclass

from .site_mass_geometry import weights
from .site_mobile_material import MobileInventory
from .site_visible_inventory import VisibleInventory


@dataclass
class Inventory:
    model: VisibleInventory | MobileInventory

    @classmethod
    def learn(cls, train, validation, seed):
        """Prefer a validated layout. Abstain if neither explanation fits."""
        table = weights(train, seed)
        layout = VisibleInventory.learn_from_mass(train, validation, seed, table=table)
        if layout is not None:
            return cls(layout)
        mobile, _ = MobileInventory.learn(train, validation, seed, table=table)
        return None if mobile is None else cls(mobile)

    def options(self, image):
        if isinstance(self.model, MobileInventory):
            return self.model.options(image, turns=True)
        return {"layout": self.model.predict(image)}

    def predict(self, image):
        if isinstance(self.model, MobileInventory):
            return self.model.predict(image, turns=True)
        return self.model.predict(image)

"""Review mobile inventories and the source of each disputed length mask."""

from dataclasses import dataclass

from .mobile_extent import MobileExtent
from .mobile_set import MobileSet
from .site_rank import RankedInventory
from .site_stem import Stem


@dataclass
class MobileReview:
    inventory: MobileSet
    ranked: RankedInventory | None
    aligned: Stem | None

    @classmethod
    def learn(cls, inventory, train, val, seed):
        """Use the model selected by site_route.Inspector from healthy photos."""
        if not isinstance(inventory, MobileSet):
            return None
        ranked = RankedInventory.learn(train, val, seed)
        pair = MobileExtent.learn(train, val, seed)
        return cls(
            inventory, ranked, Stem.learn(pair, train) if pair is not None else None
        )

    def predict(self, image, prior):
        if self.ranked is not None:
            result = self.ranked.predict(image, prior)
            if result is not prior:
                return result
        if self.aligned is None:
            return prior
        return self.aligned.predict(image, prior, self.inventory)

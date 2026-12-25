"""One training entry point for motion and appearance based component discovery."""

from .detector import Detector
from .inventory import Inventory


def fit(normal, seed, *, composition=False):
    model = Inventory.learn(normal, seed, learn_support=composition)
    if model is not None:
        if composition:
            model.learn_extents(normal, seed)
        return model
    from .materials import Materials

    model = Materials.learn(normal, seed, learn_regions=composition)
    if model is not None:
        return model
    return Detector.fit(normal, seed)

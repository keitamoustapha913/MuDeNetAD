"""One training entry point for motion and appearance based component discovery."""

from .detector import Detector
from .inventory import Inventory


def fit(normal, seed):
    model = Inventory.learn(normal, seed)
    if model is not None:
        return model
    from .materials import Materials

    model = Materials.learn(normal, seed)
    if model is not None:
        return model
    return Detector.fit(normal, seed)

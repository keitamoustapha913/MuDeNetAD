"""Use multiscale color evidence to recover or narrow mobile-object warnings."""

from dataclasses import dataclass

from .color_abundance import RelativeAbundance
from .palette_inspector import learn


def choose(previous, areas):
    if len(areas) != 3 or min(areas) <= 0:
        return None
    if not previous:
        return 1
    if max(areas) < previous and 2 * areas[1] < previous:
        return 2
    return None


@dataclass
class AbundanceInspector:
    prior: object
    color: RelativeAbundance | None

    @property
    def route(self):
        return self.prior.route

    @classmethod
    def learn(cls, train, val, seed):
        prior = learn(train, val, seed)
        color = RelativeAbundance.learn(train, val) if prior.route == "mobile" else None
        return cls(prior, color)

    def predict(self, image):
        previous = self.prior.predict(image)
        if self.color is None:
            return previous
        masks = self.color.masks(image)
        options = [masks.get(f"{i}_1_0.25") for i in range(3)]
        index = choose(
            int(previous.sum()), [int(m.sum()) if m is not None else 0 for m in options]
        )
        return previous if index is None else options[index]

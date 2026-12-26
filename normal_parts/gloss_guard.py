"""Protect warnings resembling soft material without changing the lighting scan."""

from .gloss import Gloss, GlossInspector


class GuardedGloss(Gloss):
    @classmethod
    def learn(cls, train, val, seed):
        model = super().learn(train, val, seed)
        model.guard = Gloss.learn(train, val, seed, soft=True)
        return model

    def reject(self, image, prior):
        return super().reject(image, prior) and self.guard.reject(image, prior)


class GuardedInspector(GlossInspector):
    @classmethod
    def learn(cls, train, val, seed):
        from .spill import SpillInspector

        prior = SpillInspector.learn(train, val, seed)
        return cls(
            prior,
            GuardedGloss.learn(train, val, seed) if prior.route == "mobile" else None,
        )

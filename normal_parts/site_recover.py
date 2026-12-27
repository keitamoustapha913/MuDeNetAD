"""Look for overlooked thin shadows and irregular surfaces on empty predictions."""

from . import blemish, hairline


def learn(train, val, seed, *, material_route):
    ref = hairline.reference(train)
    cut = hairline.calibrate(ref, val)
    region = blemish.region(train) if material_route else None
    if region is not None:
        net = blemish.learn(train, region, seed)
        limits = blemish.limits_from(
            [blemish.peaks(blemish.evaluate(net, region, im)[1]) for im in val]
        )

    def predict(image, prior):
        if prior.any():
            return prior
        shadow = hairline.predict(ref, cut, image, prior)
        if shadow.any() or region is None:
            return shadow
        return blemish.predict(net, region, limits, image, prior, ())

    return predict

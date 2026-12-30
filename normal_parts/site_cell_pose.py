"""Look for damaged shapes inside automatically discovered repeated cells."""

import numpy as np

from .site_axis_damage import AxisDamage
from .site_axis_fragment import Fragment
from .site_break import BreakCheck
from .site_cell_damage import centers
from .site_contrast_inventory import read
from .site_extra_shape import ExtraShape
from .site_recolored import Recolored
from .site_stable_mass import StableMass
from .site_unassigned import Unassigned

POLICIES = (
    "matched",
    "partial",
    "strip",
    "axis",
    "fragment",
    "review",
    "unrestricted",
    "local",
    "surplus",
    "residual",
    "outline",
)


def learn(train, valid, boxes, grid, seed):
    sites = centers(boxes, train.shape[1:3], grid)
    mass = StableMass.learn(train, sites, seed)
    axis = AxisDamage.learn(mass, train, valid, seed, paths=True)
    if axis is None:
        return None
    fragment = Fragment.learn(train, mass, axis.scale)
    check = None if fragment is None else BreakCheck.learn(fragment, mass, valid)
    extra = residual = recolored = None
    if fragment is not None:
        extra = ExtraShape.learn(fragment, mass, train, valid, seed)
        if extra is not None:
            extra.fringe = True
        residual = Unassigned.learn(mass, fragment, train, valid)
        recolored = Recolored.learn(mass, fragment, train, seed)
    return mass, axis, fragment, check, extra, residual, recolored


def proposals(model, image, incoming, *, surface=False):
    """None preserves an inventory alarm. Empty arrays explicitly clear a prior."""
    if model is None:
        return (incoming,) * (len(POLICIES) - 1)
    mass, axis, fragment, check, extra, residual, recolored = model
    options = axis.options(mass, image, np.zeros(image.shape[:2], bool))
    decoded = options["axis"]
    completion = None if check is None else check.predict(fragment, mass, image)
    changed = decoded if completion is None else completion
    reviewed = changed
    if check is not None and changed.any():
        reviewed = check.review(fragment, mass, image, changed)
    empty = incoming is not None and not incoming.any()
    trials = (
        (options["strip"], decoded, changed, reviewed) if empty else (incoming,) * 4
    )
    unrestricted = reviewed if reviewed.any() else incoming
    local = incoming if incoming is None else unrestricted
    surplus = final = local
    if local is None and extra is not None:
        inventory = mass.predict(image)
        candidate = extra.predict(mass, image, inventory)
        if not np.array_equal(candidate, inventory):
            surplus = final = candidate
    elif local is not None and residual is not None:
        final = residual.predict(mass, image, local)
    outline = final
    if (
        surface
        and recolored is not None
        and final is not None
        and final.any()
        and np.array_equal(final, incoming)
    ):
        outline = recolored.outline(image, final)
    return incoming, *trials, unrestricted, local, surplus, final, outline


def inspect(root, updates, boxes, grid, seed):
    def images(split):
        return np.stack([read(p) for p in sorted(root.glob(f"{split}/good/*.png"))])

    model = learn(images("train"), images("validation"), boxes, grid, seed)
    for path, options in zip(sorted(root.glob("test/*/*.png")), updates, strict=True):
        incoming = options[-1]
        surface = incoming is not None and not np.array_equal(incoming, options[1])
        yield proposals(model, read(path), incoming, surface=surface)

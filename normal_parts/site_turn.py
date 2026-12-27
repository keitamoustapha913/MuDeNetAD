"""Require independent evidence of disturbed detail before testing orientation."""

from .site_print import inspect_detail
from .spin import Spin


def correction(model, val, ref):
    spin = Spin.learn(model, val, alternatives=True)

    def refine(im, score):
        key = choose(ref, score)
        return spin.masks(im).get(key) if key else None

    return refine


def choose(ref, score, mode="confirmed"):
    if mode == "single" or mode == "alternative":
        return "normal_turn"
    _, inside, shift, _, _ = score
    if inside >= ref[:, 1].min() or shift <= ref[:, 2].max():
        return None
    return "normal_turn"


def inspect(train, val, photos, prior, seed):
    """Run print and orientation together on the masks entering site_print."""
    return inspect_detail(train, val, photos, prior, seed, correction=correction)

"""Revisit blank inventory predictions using normal support for each length."""

import cv2 as cv
import numpy as np
import torch

from . import extent_sets as ext
from . import site_end_pair as pair
from . import site_short_pair as short
from .data import read
from .site_erased_inventory import borders
from .site_joint_residue import texture
from .site_outer_match import reduced

POLICIES = ("partner_support", "material_mass", "size_support", "tip_contrast")


def incomplete(rows, expected):
    counts = (abs(rows[:, :1] / expected - 1) < 0.06).sum(0)
    return counts.min() < 3


@torch.no_grad()
def mass(image, reviewer):
    net, mu, sd = reviewer.net
    x = torch.from_numpy(texture(image)[reviewer.roi])
    return net((x - mu) / sd).sigmoid().sum().item()


def contrast(view, scores, unit):
    strength, ids = short.support(view, scores, round(unit * 0.65))
    if ids is None or len(np.unique(view[0][ids[scores[ids] > 0], 5])) < 3:
        return 0.0
    # Reverse the view to sample across the free end. The origin is at column 4.
    light = view[3][ids ^ 1, 7:12, :10].mean((0, 1)) + 1
    return strength * max(0.0, 1 - light[3] / max(light[5:9].mean(), 0.01))


def align(image):
    """Follow the brightest central strip in a narrow sweep of directions."""

    def refine(origin, axis, length):
        theta = np.arctan2(axis[1], axis[0]) + np.linspace(-0.3, 0.3, 61)
        axes = np.c_[np.cos(theta), np.sin(theta)]
        along = np.linspace(0.4 * length, 0.96 * length, 40)
        across = np.arange(-5, 6)
        grid = (
            origin
            + axes[:, None, None, :] * along[None, None, :, None]
            + (axes[:, ::-1] * [1, -1])[:, None, None, :] * across[None, :, None, None]
        )
        gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
        samples = cv.remap(
            gray, grid.reshape(-1, len(along), 2).astype("f"), None, cv.INTER_LINEAR
        ).reshape(len(axes), -1)
        level = samples.mean(1)
        return axes[level.argmax()] if np.ptp(level) > 0 else axis

    return refine


def inspect(root, paths, areas, reviewer, seed):
    expected = np.asarray(reviewer.sizes)
    if len(expected) != 2 or min(expected) <= 0 or reviewer.unit < 2:
        return
    scale = min(expected)

    def observe(im):
        return ext.crops(im, ext.proposals(im), scale), short.observe(im, scale)

    training = sorted(root.glob("train/good/*.png"))
    validation = sorted(root.glob("validation/good/*.png"))
    if not training or not validation:
        return
    sizes = []
    views = []
    for i, path in enumerate(training + validation):
        im = read(path)
        sizes.append(mass(im, reviewer))
        if i % 3 == 0 or i >= len(training):
            views.append(observe(im))
    n = len(training[::3])
    train, fragments = map(list, zip(*views[:n], strict=True))
    examples = [p for v in train if (p := ext.examples(v, expected)) is not None]
    if not examples or not any(len(p[1]) for p in examples):
        return
    forward = ext.learn(examples, seed)
    full = pair.learn(train, expected, seed)
    partial = short.learn(train, fragments, expected, forward, seed)
    if full is None or partial is None:
        return

    @torch.no_grad()
    def measure(view, fragment):
        if not incomplete(view[0][::2], expected):
            return 0.0, 0.0, None, None
        z = (
            full(torch.from_numpy(pair.ends(view))).flatten().numpy()
            if len(view[0])
            else np.empty(0)
        )
        strength, ids = pair.duplicate(view, z, expected)
        scores = (
            partial(torch.from_numpy(pair.ends(fragment)[:, :, :, :12]))
            .flatten()
            .numpy()
            if len(fragment[0])
            else np.empty(0)
        )
        return strength, contrast(fragment, scores, reviewer.unit), ids, scores

    limits = np.max([measure(*v)[:2] for v in views], 0)
    for path, area in zip(paths, areas, strict=True):
        if area:
            yield None, None, None
            continue
        im = read(path)
        if mass(im, reviewer) < min(sizes):
            roi = reviewer.roi.repeat(2, 0).repeat(2, 1)[: im.shape[0], : im.shape[1]]
            yield (borders(reduced(im), roi),) * 3
            continue
        view, fragment = observe(im)
        strength, edge, ids, scores = measure(view, fragment)
        if strength > limits[0]:
            with torch.no_grad():
                w = (
                    forward(torch.from_numpy(view[3][:, None, :, :20]))
                    .flatten()
                    .numpy()
                )
            mask = pair.outline(view, ids, expected, im.shape[:2], w)
            yield None, mask, mask
        elif edge > limits[1]:
            mask = short.propose(
                fragment,
                scores,
                view[0][::2],
                expected,
                im.shape[:2],
                0,
                reviewer.unit,
                0,
                refine=align(im),
            )[0]
            yield None, None, mask
        else:
            yield None, None, None

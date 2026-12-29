"""Learn whether a low-occupancy site contains a fragment or is empty."""

import cv2 as cv
import numpy as np
import torch
from torch import nn

from .site_stable_mass import bins


def centers(cells, shape, grid):
    return np.array(
        [
            [
                (x.start + x.stop) * shape[1] / (2 * grid[1]),
                (y.start + y.stop) * shape[0] / (2 * grid[0]),
            ]
            for y, x in cells
        ]
    )


def describe(mask, area):
    _, _, stats, _ = cv.connectedComponentsWithStats(mask.astype("B"))
    total = mask.sum()
    if not total:
        return np.zeros(3, "f")
    _, _, w, h, n = stats[1 + stats[1:, 4].argmax()]
    return np.float32([n / area, n / total, n / (w * h)])


def examples(mass, fragment, images, seed):
    """Delete the dominant component or cut it at a random projection."""
    rng = np.random.default_rng(seed)
    area = fragment.template.sum() * fragment.scale**2
    data = []
    for im in images[::3]:
        active = mass.weights[bins(im)] >= mass.threshold
        for label in (
            rng.choice(len(mass.typical), min(4, len(mass.typical)), replace=False) + 1
        ):
            region = mass.labels == label
            x, y, w, h = cv.boundingRect(region.astype("B"))
            crop = np.s_[y : y + h, x : x + w]
            mask = active[crop] & region[crop]
            _, ids, stats, _ = cv.connectedComponentsWithStats(mask.astype("B"))
            if len(stats) < 2:
                continue
            j = 1 + stats[1:, 4].argmax()
            if stats[j, 4] < 0.75 * area:
                continue
            yy, xx = np.where(ids == j)
            proj = np.stack([xx, yy], 1) @ rng.normal(size=2)
            remove = proj > np.quantile(proj, rng.uniform(0.15, 0.75))
            partial = mask.copy()
            partial[yy[remove], xx[remove]] = False
            data.append([describe(mask & (ids != j), area), describe(partial, area)])
    return np.array(data, dtype="f")


def fit(data, seed, *, steps=300):
    if not len(data):
        return None
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        net = nn.Sequential(nn.Linear(3, 16), nn.SiLU(), nn.Linear(16, 1))
        x = torch.from_numpy(data).flatten(0, 1)
        y = torch.arange(len(x)).remainder(2).float()
        opt = torch.optim.AdamW(net.parameters(), lr=0.025)
        for _ in range(steps):
            i = torch.randint(len(x), (128,))
            loss = nn.functional.binary_cross_entropy_with_logits(
                net(x[i]).flatten(), y[i]
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
    return net.eval()


METHODS = (
    "aligned",
    "axis",
    "blind",
    "visible",
    "learned",
    "constrained",
    "foreign",
    "recolor",
    "unassigned",
    "surface",
    "overlap",
)


def proposals(models, image, prior, area):
    """Compare fragment decisions on the same initial cell and palette warnings."""
    mass, axis, fragment, breaks, net, extra, recolor, unassigned, unseen, surface = (
        models
    )
    size = fragment.template.sum() * fragment.scale**2
    blank = np.zeros_like(prior)
    mask = None if area else axis.options(mass, image, blank)["axis"]
    result = {"axis": mask}
    proposal = (
        breaks.predict(fragment, mass, image) if not area or area > 2 * size else None
    )
    result["blind"] = mask if proposal is None else proposal
    result["visible"] = result["blind"]
    if proposal is not None and prior.any():
        z = describe((mass.weights[bins(image)] >= mass.threshold) & prior, size)
        if not z[0]:
            result["visible"] = mask
        if net is None or net(torch.from_numpy(z)).item() <= 0:
            proposal = None
    if proposal is not None:
        mask = proposal
    result["learned"] = mask
    if mask is not None and mask.any():
        mask = breaks.review(fragment, mass, image, mask)
    result["constrained"] = mask
    if extra is not None and prior.any():
        local = mass.predict(image)
        candidate = extra.predict(mass, image, local)
        if candidate is not local:
            mask = candidate
    result["foreign"] = mask
    rare = unseen.predict(image, blank) if area < 4 * size else blank
    if recolor is not None and area and rare.any():
        candidate = recolor.predict(unseen, image, rare)
        if candidate is not rare:
            mask = candidate
    result["recolor"] = mask
    if unassigned is not None and (not area or prior.any()):
        incoming = mask if mask is not None else prior
        candidate = unassigned.predict(mass, image, incoming)
        if candidate is not incoming:
            mask = candidate
    result["unassigned"] = mask
    if surface is not None and rare.any():
        candidate = surface.predict(mass, unseen, image, rare)
        if candidate is not rare:
            mask = candidate
    result["surface"] = mask
    if unassigned is not None and prior.any() and prior.sum() < 4 * size:
        candidate = unassigned.predict(mass, image, blank)
        if (candidate & prior).sum() > 0.5 * prior.sum():
            mask = candidate
    result["overlap"] = mask
    return result


def learn(train, val, cells, grid, seed):
    from .site_axis_damage import AxisDamage
    from .site_axis_fragment import Fragment
    from .site_break import BreakCheck
    from .site_color_density import UnseenColor
    from .site_extra_shape import ExtraShape
    from .site_recolored import Recolored
    from .site_stable_mass import StableMass
    from .site_surface_patch import SurfacePatch
    from .site_unassigned import Unassigned

    mass = StableMass.learn(train, centers(cells, train.shape[1:3], grid), seed)
    axis = AxisDamage.learn(mass, train, val, seed, paths=True)
    if axis is None:
        return None
    fragment = Fragment.learn(train, mass, axis.scale)
    if fragment is None:
        return None
    breaks = BreakCheck.learn(fragment, mass, val)
    if breaks is None:
        return None
    net = fit(examples(mass, fragment, train, seed), seed)
    extra = ExtraShape.learn(fragment, mass, train, val, seed)
    if extra is not None:
        extra.fringe = True
    recolor = Recolored.learn(mass, fragment, train, seed)
    unassigned = Unassigned.learn(mass, fragment, train, val)
    unseen = UnseenColor.learn(train, val)
    surface = SurfacePatch.learn(mass, fragment, train, seed)
    return (
        mass,
        axis,
        fragment,
        breaks,
        net,
        extra,
        recolor,
        unassigned,
        unseen,
        surface,
    )


def evaluate(models, images, masks, rows, truth):
    result = {name: list(rows) for name in METHODS}
    if models is None:
        return result
    for i, (im, small, row, target) in enumerate(
        zip(images, masks, rows, truth, strict=True)
    ):
        prior = (
            cv.resize(
                small.astype("B"), im.shape[1::-1], interpolation=cv.INTER_NEAREST
            )
            > 0
        )
        if prior.any() and prior.sum() != row[2]:
            raise ValueError("Cell mask does not match incoming prediction")
        for key, mask in proposals(models, im, prior, row[2]).items():
            if mask is not None and mask.any():
                result[key][i] = (*row[:2], mask.sum(), row[3], (mask & target).sum())
    return result


def extend(root, previous, layouts):
    from localization_metrics import load_mask

    from .data import load_normals, read

    results = {s: dict.fromkeys(METHODS, v["aligned"]) for s, v in previous.items()}
    if not layouts:
        return results
    train = load_normals(root / "train/good")
    val = load_normals(root / "validation/good")
    paths = sorted(root.glob("test/*/*.png"))
    test = [read(p) for p in paths]
    truth = [
        load_mask(root, p.parent.name, p, im.shape[:2])
        if p.parent.name != "good"
        else np.zeros(im.shape[:2], bool)
        for p, im in zip(paths, test, strict=True)
    ]
    for s, (cells, masks) in layouts.items():
        models = learn(train, val, cells, masks.shape[1:3], s)
        results[s] = evaluate(models, test, masks, previous[s]["aligned"], truth)
    return results

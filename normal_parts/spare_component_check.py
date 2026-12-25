"""Independently refit the mobile locator and measure all weak spare candidates."""

from dataclasses import asdict
from types import SimpleNamespace

import numpy as np

from localization_metrics import load_mask

from .data import load_normals, read
from .mobile_parts import MobileInventory, train_centers
from .patch_search import PatchSearch
from .ring_color_check import main
from .spare_component import SpareComponent, disk


def fit(train, validation, seed):
    search = PatchSearch.learn(train)
    points = np.stack([search.locate(im)[: search.count, :2] for im in train])
    net = train_centers(train, points, seed, True)
    radius = search.outer * max(train.shape[1:3]) / 192
    locator = SimpleNamespace(search=search, network=net, radius=radius)
    locator.locate = lambda image: MobileInventory.locate(locator, image)
    scores = np.stack([locator.locate(im)[-2:, 2] for im in validation])
    locator.ceiling = float(scores[:, 0].min())
    locator.floor = float(scores[:, 1].max())
    return locator


def check(root, baseline, seed):
    train = load_normals(root / "train/good")
    validation = load_normals(root / "validation/good")
    mobile = fit(train, validation, seed)
    model = SpareComponent.learn(mobile, train, validation)
    if model is None:
        return {"usable": False}
    candidates = {}
    for key, (_, predicted, foreground) in baseline["counts"].items():
        path = root / "test" / (key + ".png")
        image = read(path)
        peaks = mobile.locate(image)
        if (
            peaks[-2, 2] < mobile.ceiling
            or not mobile.floor < peaks[-1, 2] < mobile.ceiling
        ):
            continue
        truth = (
            load_mask(root, path.parent.name, path, image.shape[:2])
            if foreground
            else np.zeros(image.shape[:2], bool)
        )
        region = disk(truth.shape, peaks[-1, :2], model.radius)
        mask = model.predict(image, peaks)

        def counts(m, truth=truth, foreground=foreground):
            return (
                [int((m & truth).sum()), int(m.sum()), foreground]
                if m is not None
                else None
            )

        candidates[key] = {
            "spare": peaks[-1].tolist(),
            "silent": not predicted,
            "disk": counts(region),
            "mask": counts(mask),
        }
    return {
        "usable": True,
        "limits": asdict(model),
        "validation_floor": mobile.floor,
        "images": len(baseline["counts"]),
        "candidates": candidates,
    }


if __name__ == "__main__":
    main(check, __doc__)

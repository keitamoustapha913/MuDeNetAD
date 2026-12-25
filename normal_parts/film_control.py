"""Insert translucent strips into held-out normal photographs before re-detection."""

import numpy as np

from .data import load_normals, read
from .film import Film
from .film_layers import overlay, strip
from .ring_color_check import discover, main


def check(root, baseline, seed):
    train = load_normals(root / "train/good")
    validation = load_normals(root / "validation/good")
    models = [
        m for m in discover(train, validation, seed, surface=Film) if m is not None
    ]
    rng = np.random.default_rng(130)
    results = {}
    for key in sorted(baseline["counts"]):
        if not key.startswith("good/"):
            continue
        image = read(root / "test" / (key + ".png"))
        for index, model in enumerate(models):
            found = model.inventory.components(image)
            if found is None:
                continue
            truth = strip(image.shape[:2], found[0][rng.integers(len(found[0]))], rng)
            for opacity in (0.1, 0.2, 0.3):
                modified = overlay(image, truth, opacity)
                moved = model.inventory.components(modified)
                masks = (
                    {}
                    if moved is None
                    else dict(model.at_positions(modified, moved[0]))
                )
                fixed = dict(model.at_positions(modified, found[0]))
                masks.update({"fixed_" + name: mask for name, mask in fixed.items()})
                counts = {"detected": moved is not None}
                for name in (
                    "edges",
                    "neural",
                    "joint",
                    "fixed_edges",
                    "fixed_neural",
                    "fixed_joint",
                ):
                    mask = masks.get(name, np.zeros_like(truth))
                    counts[name] = [
                        int((mask & truth).sum()),
                        int(mask.sum()),
                        int(truth.sum()),
                    ]
                results.setdefault(str(opacity), {})[f"{index}/{key}"] = counts
    return {"limits": [m.report() for m in models], "counts": results}


if __name__ == "__main__":
    main(check, __doc__)

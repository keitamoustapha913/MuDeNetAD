"""Compare paired edges, learned film appearance and agreement on every image."""

import numpy as np

from localization_metrics import load_mask

from .data import load_normals, read
from .film import Film
from .ring_color_check import discover, main


def check(root, baseline, seed):
    train = load_normals(root / "train/good")
    validation = load_normals(root / "validation/good")
    models = [
        m for m in discover(train, validation, seed, surface=Film) if m is not None
    ]
    counts = {name: {} for name in ("edges", "neural", "joint")}
    for key, (_, _, truth) in baseline["counts"].items():
        path = root / "test" / (key + ".png")
        image = read(path)
        proposals = {}
        for model in models:
            for name, m in model.proposals(image):
                proposals.setdefault(name, m)
        if not proposals:
            continue
        gt = (
            load_mask(root, path.parent.name, path, image.shape[:2])
            if truth
            else np.zeros(image.shape[:2], bool)
        )
        for name, mask in proposals.items():
            counts[name][key] = [int((mask & gt).sum()), int(mask.sum()), int(gt.sum())]
    return {
        "limits": [m.report() for m in models],
        "counts": counts,
        "images": len(baseline["counts"]),
    }


if __name__ == "__main__":
    main(check, __doc__)

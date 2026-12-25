"""Test foreground recovery on held photographs and controlled translucent layers."""

from copy import copy

import numpy as np

from localization_metrics import load_mask

from .data import load_normals, read
from .film import Film
from .film_layers import overlay, strip
from .film_recovery import Foreground
from .ring_color_check import discover, main


def check(root, baseline, seed):
    train = load_normals(root / "train/good")
    val = load_normals(root / "validation/good")
    models = [m for m in discover(train, val, seed, surface=Film) if m is not None]
    rng = np.random.default_rng(130)
    results = []
    for model in models:
        recover = Foreground.learn(model.inventory, train, seed)
        lower = copy(model.inventory)
        lower.level *= 0.7

        def observe(im, truth, model=model, recover=recover, lower=lower):
            simple = lower.components(im)
            outputs = {}
            for name, rows in [
                ("lower", simple[0] if simple is not None else None),
                ("learned", recover.locate(im)),
            ]:
                masks = {} if rows is None else dict(model.at_positions(im, rows))
                outputs[name] = {
                    "found": rows is not None,
                    "counts": {
                        k: [
                            int((mask & truth).sum()),
                            int(mask.sum()),
                            int(truth.sum()),
                        ]
                        for k, mask in masks.items()
                    },
                }
            return outputs

        raw = {}
        synth = {}
        for key in sorted(baseline["counts"]):
            path = root / "test" / (key + ".png")
            im = read(path)
            clean = key.startswith("good/")
            gt = (
                np.zeros(im.shape[:2], bool)
                if clean
                else load_mask(root, path.parent.name, path, im.shape[:2])
            )
            raw[key] = observe(im, gt)
            if clean and (found := model.inventory.components(im)) is not None:
                truth = strip(im.shape[:2], found[0][rng.integers(len(found[0]))], rng)
                for alpha in (0.1, 0.2, 0.3):
                    synth.setdefault(str(alpha), {})[key] = observe(
                        overlay(im, truth, alpha), truth
                    )
        results.append({"original": raw, "synthetic": synth, "limits": model.report()})
    return results


if __name__ == "__main__":
    main(check, __doc__)

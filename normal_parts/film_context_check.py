"""Measure agreement on real images and previously held-out synthetic layers."""

import numpy as np

from localization_metrics import load_mask

from .data import load_normals, read
from .film_context import VIEWS, BandScore, agreement, examples, observe
from .film_layers import overlay, strip
from .film_recovery import Foreground
from .ring_color_check import discover, main


class Comparison:
    @classmethod
    def learn(cls, inventory, train, validation, seed):
        foreground = Foreground.learn(inventory, train, seed)
        samples = examples(foreground, train, validation, seed)
        if samples is None:
            return None
        models = {mode: BandScore.fit(samples, seed, mode=mode) for mode in VIEWS}
        models["no_distractors"] = BandScore.fit(
            samples, seed, mode="wide", distractors=False
        )
        return inventory, foreground, models


def measure(image, truth, foreground, models):
    sample = observe(image, foreground.locate(image))
    result = {}
    masks = {
        name: model.predict(image.shape[:2], sample) for name, model in models.items()
    }
    masks["agreement"] = agreement(masks)
    for name, mask in masks.items():
        if mask is not None:
            result[name] = [
                int((mask & truth).sum()),
                int(mask.sum()),
                int(truth.sum()),
            ]
    return result


def check(root, baseline, seed):
    train = load_normals(root / "train/good")
    val = load_normals(root / "validation/good")
    result = []
    rng = np.random.default_rng(130)
    for fit in discover(train, val, seed, surface=Comparison):
        if fit is None:
            continue
        inventory, foreground, models = fit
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
            raw[key] = measure(im, gt, foreground, models)
            if clean and (found := inventory.components(im)) is not None:
                truth = strip(im.shape[:2], found[0][rng.integers(len(found[0]))], rng)
                for alpha in (0.1, 0.2, 0.3):
                    synth.setdefault(str(alpha), {})[key] = measure(
                        overlay(im, truth, alpha), truth, foreground, models
                    )
        result.append(
            {
                "original": raw,
                "synthetic": synth,
                "models": {k: m.report() for k, m in models.items()},
            }
        )
    return result


if __name__ == "__main__":
    main(check, __doc__)

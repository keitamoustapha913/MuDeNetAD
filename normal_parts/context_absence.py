"""Find a missing context by learning the coverage of predictive material."""

from dataclasses import dataclass

import numpy as np
import torch


def envelope(frequency, coverage=0.95):
    """Smallest superlevel set containing at least the requested normal mass."""
    if not 0 < coverage <= 1 or np.any(frequency < 0):
        raise ValueError("Invalid spatial distribution")
    counts = np.sort(frequency.ravel())[::-1]
    if not counts.size or not counts[0]:
        return np.zeros_like(frequency, bool)
    mass = np.cumsum(counts, dtype=float)
    return frequency >= counts[np.searchsorted(mass, coverage * mass[-1])]


@torch.no_grad()
def response(models):
    # Evaluate each distinct quantized color once at the center of its bin.
    colors = torch.tensor(
        np.indices((32, 32, 32)).reshape(3, -1).T, dtype=torch.float32
    )
    values = torch.stack(
        [net((colors * 8 + 3.5) / 127.5 - 1).norm(dim=1) for net in models]
    )
    return values.mean(0).numpy() > 0.5


@dataclass
class ContextAbsence:
    colors: np.ndarray
    region: np.ndarray
    limit: int

    @classmethod
    def learn(cls, pixels, train, val, points=None):
        from .code_pixels import bins

        colors = response([models["neural"] for models in pixels.neural.values()])
        freq = np.zeros(train.shape[1:3], np.int32)
        radius = pixels.code.radius
        for i, im in enumerate(train):
            selected = colors[bins(im)]
            if points is not None:
                for x, y in np.rint(points[i]).astype(int):
                    selected[
                        max(0, y - radius) : y + radius, max(0, x - radius) : x + radius
                    ] = False
            freq += selected
        region = envelope(freq)
        limit = min(int((colors[bins(im)] & region).sum()) for im in val)
        return cls(colors, region, limit)

    def predict(self, image, *, visibility=None):
        from .code_pixels import bins

        if visibility is not None and not complete(*visibility):
            return np.zeros_like(self.region)
        present = self.colors[bins(image)] & self.region
        if present.sum() < self.limit:
            return self.region & ~present
        return np.zeros_like(present)


def complete(scores, threshold):
    return bool(len(scores) and np.all(np.asarray(scores) >= threshold))


def recount(base, pixels, absence, *, require_parts=False):
    from .paired_code_results import summarize

    if absence["links"] != base["links"] or absence["evidence"] != base["evidence"]:
        raise ValueError("Different fitted links")
    extra = absence["images"]
    if not extra.keys() <= base["images"].keys():
        raise ValueError("Unexpected image")
    rows = {}
    for key, (t, _, _, h, p, links) in base["images"].items():
        if links:
            h, p = pixels["images"][key]["neural"]
        a, b = h, p
        if key in extra:
            if [h, p] != extra[key]["neural"]:
                raise ValueError("Inconsistent neural baseline")
            if not require_parts or complete(
                absence["scores"][key], absence["threshold"]
            ):
                a, b = extra[key]["missing"]
        rows[key] = [t, h, p, a, b, links]
    return [summarize(rows, v) for v in (False, True)]


if __name__ == "__main__":
    import argparse
    import json
    from pathlib import Path

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("base", type=Path)
    parser.add_argument("pixels", type=Path)
    parser.add_argument("--require-parts", action="store_true")
    args = parser.parse_args()
    base, pixels, archive = [
        json.loads(path.read_text()) for path in (args.base, args.pixels, args.archive)
    ]
    for name, runs in base.items():
        for seed, record in runs.items():
            print(
                name,
                seed,
                *recount(
                    record,
                    pixels[name][seed],
                    archive[name][seed],
                    require_parts=args.require_parts,
                ),
            )

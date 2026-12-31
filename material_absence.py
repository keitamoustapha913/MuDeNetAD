"""Learn complete loss of a recurring material from mixed healthy samples."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch
from torch import nn

from normal_parts.area_landmarks import thumbnail


def chroma(image):
    return image.max(-1) - image.min(-1)


def regions(fields):
    avg = fields.mean(0)
    _, mask = cv.threshold(np.uint8(avg * 255), 0, 1, cv.THRESH_OTSU)
    n, labels, stats, _ = cv.connectedComponentsWithStats(mask)
    for j in range(1, n):
        if stats[j, 4] >= 0.05 * mask.size and (labels == 0).any():
            yield labels == j, labels == 0


def describe(values):
    return np.quantile(values, np.arange(1, 10) / 10, axis=-1).T.astype("f")


@torch.random.fork_rng(devices=[])
def learn(fields, region, background, seed):
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    # Pair a background sample with partial to full coverage from the same view.
    size = int(region.sum())
    foreground = fields[:, region]
    bg = fields[:, background]
    empty = np.take_along_axis(
        bg, rng.integers(bg.shape[1], size=foreground.shape), axis=1
    )
    amount = rng.uniform(0.25, 1, (len(fields), 1))
    occupied = np.where(rng.random((len(fields), size)) < amount, foreground, empty)
    data = torch.from_numpy(describe(np.concatenate([empty, occupied])))
    y = torch.arange(len(data)) < len(fields)
    mean = data.mean(0)
    scale = data.std(0).clamp_min(1e-5)
    net = nn.Sequential(nn.Linear(data.shape[1], 16), nn.SiLU(), nn.Linear(16, 1))
    opt = torch.optim.AdamW(net.parameters(), lr=0.02)
    for _ in range(200):
        loss = nn.functional.binary_cross_entropy_with_logits(
            net((data - mean) / scale).flatten(), y.float()
        )
        opt.zero_grad()
        loss.backward()
        opt.step()

    @torch.no_grad()
    def score(samples):
        x = torch.from_numpy(describe(samples[:, region]))
        return net((x - mean) / scale).flatten().numpy()

    return score


@dataclass
class MaterialAbsence:
    parts: list

    @classmethod
    def fit(cls, train, valid, seed):
        fields = np.stack([chroma(thumbnail(im)) for im in train])
        held = np.stack([chroma(thumbnail(im)) for im in valid])
        parts = []
        for region, bg in regions(fields):
            score = learn(fields, region, bg, seed)
            if score(held).max() < 0 and score(fields).max() < 0:
                parts.append((region, score))
        return cls(parts)

    def proposals(self, image):
        field = chroma(thumbnail(image))[None]
        for region, score in self.parts:
            if score(field)[0] > 0:
                yield (
                    cv.resize(
                        region.astype("B"),
                        image.shape[1::-1],
                        interpolation=cv.INTER_NEAREST,
                    )
                    > 0
                )

    def predict(self, image, prior):
        if not prior.any():
            return prior
        result = prior
        for mask in self.proposals(image):
            if mask.sum() > prior.sum() and (prior & mask).any():
                result = result | mask
        return result


def fit_scenes_with_absence(roots, seed):
    """Apply the absence review in the aligned camera frame."""
    from material_boundary_review import fit_reviewed_scenes

    return fit_reviewed_scenes(roots, seed, MaterialAbsence)


if __name__ == "__main__":
    import argparse
    import json
    from pathlib import Path

    from normal_parts.live_evaluate import report
    from normal_parts.live_inventory_check import measure

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seed", type=int)
    parser.add_argument("roots", nargs="+", type=Path)
    args = parser.parse_args()
    if len({root.name for root in args.roots}) != len(args.roots):
        parser.error("Use distinct collection names")
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    models = fit_scenes_with_absence(args.roots, args.seed)
    rows = {
        root.name: measure(root, model)
        for root, model in zip(args.roots, models, strict=True)
    }
    print(json.dumps({"seed": args.seed, **report(rows)}, allow_nan=False))

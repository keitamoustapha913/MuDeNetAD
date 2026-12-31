"""Learn whether an item crop is well centered from healthy frame shifts."""

import cv2 as cv
import numpy as np
import torch
from torch import nn

from . import item_film as film
from .site_film import overlay


def shifted(images, frames, seed):
    rng = np.random.default_rng(seed)
    shape = frames.shape[:2]
    angle = rng.uniform(-np.pi, np.pi, shape)
    offset = (
        np.stack([np.cos(angle), np.sin(angle)], -1)
        * rng.uniform(0.3, 1, (*shape, 1))
        * 32
    )
    moved = frames.copy()
    moved[..., 2] += np.einsum("...ij,...j->...i", frames[..., :2], offset)
    return film.items.dep.views(images, moved)


def edits(bank, seed):
    rng = np.random.default_rng(seed)
    ims, targets = zip(*(overlay(im, rng) for im in bank), strict=True)
    return np.stack(ims), np.stack(targets) > 0.5


def encode(bank):
    small = np.stack(
        [cv.resize(im, (12, 12), interpolation=cv.INTER_AREA) for im in bank]
    )
    return torch.from_numpy(small).reshape(len(bank), -1).float() / 128 - 1


@torch.random.fork_rng(devices=[])
def fit(bank, moved, seed):
    torch.manual_seed(seed)
    if len(bank) != len(moved) or not len(bank):
        raise ValueError("Expected paired original and shifted crops")
    x = encode(np.concatenate([bank, moved]))
    y = torch.arange(len(x)) // len(bank)
    net = nn.Sequential(nn.Linear(x.shape[1], 64), nn.SiLU(), nn.Linear(64, 1))
    opt = torch.optim.AdamW(net.parameters(), lr=0.003)
    for _ in range(500):
        ids = torch.randint(len(x), (128,))
        loss = nn.functional.binary_cross_entropy_with_logits(
            net(x[ids]).flatten(), y[ids].float()
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval()


@torch.no_grad()
def scores(net, bank):
    return net(encode(bank)).flatten().numpy()


def classifiers(bank, images, frames):
    moved = shifted(images, frames, 42)
    return [fit(bank, moved, s) for s in (42, 7)]


def assess(nets, models, images, frames, seed):
    """Compare aligned and displaced crops using the same artificial overlays."""
    group, films, calibration = models
    clean = film.items.dep.views(images, frames)
    moved = shifted(images, frames, seed)
    altered, truth = edits(clean, seed)
    altered_shift, _ = edits(moved, seed)

    def accepted(batch):
        old = film.support(batch, group)[0] >= calibration[0]
        return np.stack([old, *[scores(net, batch) <= 0 for net in nets]], 1)

    counts = [
        accepted(batch).sum(0).tolist()
        for batch in (clean, moved, altered, altered_shift)
    ]
    _, _, weighted, fields = film.evidence(films, altered, group)
    eligible = (weighted > calibration[1][1]).all(1)
    decisions = accepted(altered) & eligible[:, None]
    pred = fields > calibration[-1]
    hits = (pred & truth).sum((1, 2))
    dice = 200 * hits / (truth.sum((1, 2)) + pred.sum((1, 2))).clip(min=1)
    by_image = (decisions * dice[:, None]).reshape(len(images), -1, 3).mean(1)
    return {
        "size": len(clean),
        "accepted": counts,
        "available": int(eligible.sum()),
        "detected": decisions.sum(0).tolist(),
        "dice": by_image.mean(0).tolist(),
        "by_image": by_image.tolist(),
    }


def learn(root, *, audit=False):
    base = film.learn(root)
    if not base:
        return []
    train = film.load_normals(root / "train/good")
    models = []
    for cell, params, group, films, calibration in base:
        bank, frames = film.items.crops(train, cell, params)
        nets = classifiers(bank, train, frames)
        checks = []
        if audit:
            val = film.load_normals(root / "validation/good")
            vf = film.items.crops(val, cell, params)[1]
            checks = [
                assess(nets, (group, films, calibration), val, vf, seed)
                for seed in (111, 231, 347)
            ]
        models.append((cell, params, group, films, calibration, nets, checks))
    return models


def proposals(images, models):
    outputs = [{} for _ in images]
    for cell, params, group, films, calibration, nets, _ in models:
        bank, frames = film.items.crops(images, cell, params)
        coverage, _, signed, fields = film.evidence(films, bank, group)
        choices = np.stack([scores(net, bank) <= 0 for net in nets], 1)
        for i in np.flatnonzero((signed > calibration[1][1]).all(1)):
            frame = frames.reshape(-1, 2, 3)[i]
            if not np.isfinite(frame).all():
                continue
            mask = film.project(fields[i], frame, images.shape[1:3], calibration[-1])
            out = outputs[i // params[0]]
            for j, ok in enumerate((True, coverage[i] >= calibration[0], *choices[i])):
                if ok and mask.any():
                    out[j] = out.get(j, False) | mask
    return outputs


def inspector(root, seed):
    index = (42, 7).index(seed) + 2
    models = learn(root)

    def predict(image, previous):
        return proposals(image[None], models)[0].get(index, previous)

    return predict


def record(root):
    models = learn(root, audit=True)
    if not models:
        return None
    paths = [
        p
        for group in film.GROUPS
        for p in sorted((root / "test" / group).glob("*.png"))
    ]
    rows = {}
    for offset in range(0, len(paths), 32):
        batch = paths[offset : offset + 32]
        images = np.stack([film.read(p) for p in batch])
        for path, masks in zip(batch, proposals(images, models), strict=True):
            if masks:
                shape = images.shape[1:3]
                group = path.parent.name
                truth = (
                    np.zeros(shape, bool)
                    if group == "good"
                    else film.load_mask(root, group, path, shape)
                )
                rows[group + "/" + path.stem] = [
                    film.count(masks[j], truth) if j in masks else None
                    for j in range(4)
                ]
    return {"validation": [m[-1] for m in models], "test": rows}


if __name__ == "__main__":
    import argparse
    import json
    from pathlib import Path

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    roots = parser.parse_args().roots
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    print(
        json.dumps(
            {r.name: record(r) for r in roots}, separators=(",", ":"), allow_nan=False
        )
    )

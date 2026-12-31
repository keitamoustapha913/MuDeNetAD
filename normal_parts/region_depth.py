"""Learn appearance membership and interior depths from recurring regions."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch
from torch import nn

from localization_metrics import load_mask

from . import change_regions, interior_flow, surface_choice
from . import site_item_density as density
from .data import load_normals, read
from .edge_search import outlines
from .logical_scan_check import count
from .pose_shortfall import SEEDS
from .role_vacancy_check import GROUPS
from .surface_coherence import region


@torch.random.fork_rng(devices=[])
def fit(train, mask, seed):
    """Balance examples from the discovered region and its complement."""
    if not mask.any() or mask.all():
        raise ValueError("Need both inside and outside samples")
    rng = np.random.default_rng(seed)

    def sample(select):
        y, x = np.where(select)
        j = rng.integers(len(y), size=(len(train), 1024))
        colors = train[np.arange(len(train))[:, None], y[j], x[j]]
        return torch.from_numpy(colors.reshape(-1, 3)).float() / 128 - 1

    a, b = sample(mask), sample(~mask)
    torch.manual_seed(seed)
    net = nn.Sequential(
        nn.Linear(3, 24), nn.SiLU(), nn.Linear(24, 16), nn.SiLU(), nn.Linear(16, 1)
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.005)
    for _ in range(900):
        i = torch.randint(len(a), (512,))
        loss = nn.functional.softplus(torch.cat([-net(a[i]), net(b[i])])).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval()


@torch.no_grad()
def membership(image, net):
    x = torch.from_numpy(image[::3, ::3].copy()).float() / 128 - 1
    return net(x).squeeze(-1).numpy()


def depth(scores, cut):
    m = cv.morphologyEx(
        (scores > cut).astype("B"), cv.MORPH_CLOSE, np.ones((5, 5), "B")
    )
    # Missing context outside the crop must count as background.
    return cv.distanceTransform(np.pad(m, 1), cv.DIST_L2, 5)[1:-1, 1:-1]


def levels(scores):
    result = []
    for cut in (0, float(np.median(scores))):
        distances = np.stack([depth(v, cut) for v in scores])
        positive = distances[distances > 0]
        if not len(positive):
            return None
        threshold = cv.threshold(positive.astype("B"), 0, 1, cv.THRESH_OTSU)[0]
        result.append((cut, threshold))
    return result


@torch.no_grad()
def response(im, mask, gates, models):
    selections = []
    for net, limits in gates:
        z = membership(im, net)
        selections.extend((depth(z, cut) > d) & mask for cut, d in limits)
    union = np.logical_or.reduce(selections)
    x = torch.from_numpy(interior_flow.features(im)[union])
    raw = np.zeros((len(models), *union.shape), "f")
    if len(x):
        for v, (model, mu, sd) in zip(raw, models, strict=True):
            v[union] = model((x - mu) / sd).numpy()
    return np.array(
        [[cv.blur(v * m, (11, 11)) for v in raw] for m in selections]
    ).reshape(len(gates), 2, len(models), *union.shape)


def learn(root):
    train = load_normals(root / "train/good")
    masks = change_regions.stable(train)
    i, _, _ = surface_choice.choose(train, masks, 42)
    if i is None or masks[i].all():
        return None
    mask = masks[i]
    crop = region(mask)
    inside = mask[crop][::3, ::3]
    gates = []
    for seed in SEEDS:
        net = fit(train[::3], mask, seed)
        limits = levels([membership(im[crop], net) for im in train[::3]])
        if limits is None:
            return None
        gates.append((net, limits))
    bank = np.concatenate(
        [interior_flow.features(im[crop])[inside] for im in train[::3]]
    )
    models = [density.fit(bank, s) for s in SEEDS]

    def fields(im):
        return response(im[crop], inside, gates, models)

    limits = np.max(
        [
            fields(read(p)).max((-2, -1))
            for p in sorted(root.glob("validation/good/*.png"))
        ],
        axis=0,
    )
    if not np.isfinite(limits).all() or limits.min() <= 0:
        return None
    return mask, fields, limits, [v for _, v in gates]


def decisions(fields, limits):
    # Both density models must agree at the same point within one selection.
    return (fields / limits[..., None, None]).min(2)


def candidates(scores, mask):
    crop = region(mask)
    if scores.max() <= 1:
        return None
    out = np.zeros_like(mask, bool)
    out[crop] = list(outlines(scores, mask[crop]))[-1]
    return out


def inspector(root, seed):
    trained = learn(root)
    idx = SEEDS.index(seed)

    def predict(image, previous):
        if trained is None or previous.any():
            return previous
        mask, fields, limits, _ = trained
        proposal = candidates(decisions(fields(image), limits)[idx].max(0), mask)
        return previous if proposal is None else proposal

    return predict


def record(root):
    trained = learn(root)
    if trained is None:
        return None
    mask, fields, limits, levels_used = trained
    test = {}
    for group in GROUPS:
        for path in sorted((root / "test" / group).glob("*.png")):
            scores = decisions(fields(read(path)), limits)
            peaks = scores.max((-2, -1))
            if peaks.max() <= 1:
                continue
            truth = (
                np.zeros_like(mask, bool)
                if group == "good"
                else load_mask(root, group, path, mask.shape)
            )
            areas = []
            for a, b in scores:
                row = []
                for v in (a, b, np.maximum(a, b)):
                    m = candidates(v, mask)
                    row.append(None if m is None else count(m, truth))
                areas.append(row)
            test[group + "/" + path.stem] = [peaks.tolist(), areas]
    return {"limits": limits.tolist(), "levels": levels_used, "test": test}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    print(
        json.dumps(
            {r.name: record(r) for r in parser.parse_args().roots},
            allow_nan=False,
            separators=(",", ":"),
        )
    )

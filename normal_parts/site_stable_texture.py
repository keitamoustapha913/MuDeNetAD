"""Identify local texture changes within a recurring, stable material."""

import cv2 as cv
import numpy as np
import torch
from torch import nn

from . import site_material_spread as spread
from .site_material_codes import patches

METHODS = ("local_vote", "memory", "texture", "joint", "refined")


def stable(x):
    """Check that image-to-image drift is small relative to patch variation."""
    total = x.reshape(-1, x.shape[-1]).std(0)
    drift = x.mean(1).std(0)
    return total.min() > 0 and np.mean(drift / total) < 0.25


def fit(train, seed):
    """Distinguish intact patches from noise and inconsistent spatial scales."""
    x = torch.from_numpy(train.reshape(-1, 12))
    mu = x.mean(0)
    sd = x.std(0).clip(1e-6)
    x = (x - mu) / sd
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        net = nn.Sequential(
            nn.Linear(12, 48), nn.SiLU(), nn.Linear(48, 24), nn.SiLU(), nn.Linear(24, 1)
        )
        opt = torch.optim.AdamW(net.parameters(), lr=0.006)
        for _ in range(600):
            p = x[torch.randint(len(x), (512,))]
            q = p + torch.randn_like(p) * torch.rand((512, 1)) * 0.8
            q[256:, 6:] = p[:256, 6:]
            loss = nn.functional.binary_cross_entropy_with_logits(
                net(torch.cat([p, q])).flatten(), torch.arange(1024).ge(512).float()
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
    return net.eval(), mu, sd


def responses(train, core, seed):
    reference = train[:, core]
    net, mu, sd = fit(reference, seed)
    bank = reference.reshape(-1, 12)
    scale = bank.std(0).clip(1e-5)
    cv.setRNGSeed(42)
    tree = cv.flann_Index(bank / scale, {"algorithm": 1, "trees": 3})

    @torch.no_grad()
    def score(images):
        x = images[:, core]
        neural = nn.functional.softplus(net((torch.from_numpy(x) - mu) / sd))[
            :, :, 0
        ].numpy()
        memory = tree.knnSearch(x.reshape(-1, 12) / scale, 1, params={"checks": 24})[
            1
        ].reshape(x.shape[:2])
        out = np.zeros((*images.shape[:3], 2), "f")
        out[:, core] = np.stack([memory, neural], 2)
        return np.stack([cv.blur(field, (3, 3)) for field in out])

    return score


@torch.no_grad()
def agreement(model, test, core, index):
    net, mu, sd = model
    return (
        net((torch.from_numpy(test[:, core]) - mu) / sd)
        .softmax(-1)[:, :, index]
        .mean(1)
        .numpy()
    )


def outline(field, shape):
    y, x = np.indices(shape, dtype="f") / 8
    return cv.remap(field, x, y, cv.INTER_LINEAR) > 0.35 * field.max()


def candidates(field, shape, area, prior):
    if prior and prior != area:
        return {}
    distance, score = field.transpose(2, 0, 1)
    result = {}
    for name, response in (
        ("memory", distance),
        ("texture", score),
        ("joint", np.maximum(distance, score)),
    ):
        if response.max() > 1:
            result[name] = outline(response, shape)
    if "joint" in result:
        result["refined"] = result["joint"]
        if prior:
            del result["joint"]
    return result


def compare(parts, mobile, features, seed, previous, truth):
    result = {name: list(previous) for name in METHODS}
    train, val, test = features
    train = train[::4]
    indices = spread.participants(parts, mobile)
    if not indices:
        return result
    model = spread.train_core(train, parts, seed)
    winners = np.zeros(len(test))
    for j in indices:
        core = spread.interiors(parts)[j]
        if not stable(train[:, core]):
            continue
        score = responses(train, core, seed)
        limits = score(val).max((0, 1, 2)).clip(1e-6) * np.array([2, 1.25], "f")
        fields = score(test) / limits
        same = agreement(model, test, core, j)
        area = int(
            cv.resize(
                parts[j][0].astype("B"),
                mobile.shape[::-1],
                interpolation=cv.INTER_NEAREST,
            ).sum()
        )
        for i, (field, row) in enumerate(zip(fields, previous, strict=True)):
            if same[i] < 0.8 or field.max() <= winners[i]:
                continue
            masks = candidates(field, mobile.shape, area, row[2])
            if not masks:
                continue
            winners[i] = field.max()
            for name in METHODS[1:]:
                mask = masks.get(name)
                result[name][i] = (
                    row
                    if mask is None
                    else (*row[:2], mask.sum(), row[3], (mask & truth[i]).sum())
                )
    return result


def extend(root, previous, targets, mixtures):
    from localization_metrics import load_mask

    from .data import read

    result = {s: dict.fromkeys(METHODS, v["local_vote"]) for s, v in previous.items()}
    if not mixtures:
        return result
    paths = sorted(root.glob("test/*/*.png"))
    shape = read(paths[0]).shape[:2]
    truth = [
        np.zeros(shape, bool)
        if p.parent.name == "good"
        else load_mask(root, p.parent.name, p, shape)
        for p in paths
    ]
    features = [
        np.stack([patches(read(p)) for p in group])
        for group in (
            sorted(root.glob("train/good/*.png")),
            sorted(root.glob("validation/good/*.png")),
            paths,
        )
    ]
    for s, mix in mixtures.items():
        result[s] = compare(
            targets[s].parts,
            mix.crowd.part,
            features,
            s,
            previous[s]["local_vote"],
            truth,
        )
    return result

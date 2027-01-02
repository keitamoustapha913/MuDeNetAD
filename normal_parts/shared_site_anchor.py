"""Use evidence of a surviving extension to orient a broken body."""

import cv2 as cv
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .shared_site_bends import features, strength
from .shared_site_completion import aligned
from .shared_site_fragment import encode, rotate, template


def window(bank):
    profile = bank[:, 0].mean(0).amax(0)
    # Begin outside the left edge of the aligned healthy body.
    width = int(torch.where(profile > 0.1)[0].min()) * 2
    if width < 8:
        raise ValueError("No exterior window")
    mid = bank.shape[-1]
    return np.s_[mid - width // 2 : mid + width // 2 + 1, :width]


def samples(images, cut, side, region):
    pairs = []
    rng = np.random.default_rng(42)
    for im in images:
        for _, _, matrix in aligned(im, cut, side):
            crop = cv.warpAffine(
                im,
                matrix,
                (side, side),
                flags=cv.INTER_LINEAR | cv.WARP_INVERSE_MAP,
                borderMode=cv.BORDER_REFLECT,
            )
            pair = [crop[region], crop[::-1, ::-1][region]]
            # Rotate around a point within the body to see clutter from alternative directions.
            for angle in rng.uniform(30, 150, 2):
                anchor = (
                    (side - 1) / 2 + rng.uniform(-1, 1) * side / 6,
                    (side - 1) / 2,
                )
                rotation = cv.getRotationMatrix2D(anchor, float(angle), 1)
                other = cv.warpAffine(
                    crop, rotation, (side, side), borderMode=cv.BORDER_REFLECT
                )
                pair.extend([other[region], other[::-1, ::-1][region]])
            pairs.append(pair)
    return np.array(pairs)


@torch.random.fork_rng(devices=[])
def fit(x, seed, steps=250):
    torch.manual_seed(seed)
    y = strength(x[:, :2]).argmax(1)
    net = nn.Sequential(
        nn.Flatten(), nn.Linear(x[0, 0].numel(), 32), nn.SiLU(), nn.Linear(32, 1)
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.002)
    for _ in range(steps):
        ids = torch.randint(len(x), (64,))
        logits = net(x[ids].flatten(0, 1)).reshape(-1, x.shape[1])
        loss = F.binary_cross_entropy_with_logits(
            logits, F.one_hot(y[ids], x.shape[1]).float()
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval()


def scan(im, pt, center, side, region, angles):
    crops = []
    for a in angles:
        mat = cv.getRotationMatrix2D(tuple(center), -float(a), 1)
        mat[:, 2] += pt - center
        crop = cv.warpAffine(
            im,
            mat,
            (side, side),
            flags=cv.INTER_LINEAR | cv.WARP_INVERSE_MAP,
            borderMode=cv.BORDER_REFLECT,
        )
        crops.append(crop[region])
    return np.array(crops)[:, None]


def narrow(x):
    mid = x.size(-2) // 2
    return x[..., mid - 3 : mid + 4, :]


def contrast(x):
    response = x.amin(2)
    mid = response.size(2) // 2
    center = response[:, :, mid - 3 : mid + 4].amax(2)
    sides = torch.cat([response[:, :, : mid - 3], response[:, :, mid + 4 :]], 2)
    return (center - sides.mean(2)).mean(2)


@torch.no_grad()
def limits(net, hard, local, valid, clean):
    score = net(valid.flatten(0, 1)).view(-1, 2)
    s = strength(valid)
    rejected = hard(valid.flatten(0, 1)).view(-1, 2)
    small = local(narrow(valid).flatten(0, 1)).view(-1, 2)
    return {
        k: float(v.amax(1).quantile(0.05))
        for k, v in (
            ("signal", s),
            ("learned", score),
            ("contrast", contrast(valid)),
            ("angles", rejected),
            ("narrow", small),
            ("clean", strength(clean)),
        )
    }


@torch.no_grad()
def proposals(im, item, bank, model, region, scaling, cut):
    body, net, hard, local, thresholds = model
    obs, pt = item
    seen = obs[0, 0].numpy()
    out = body(encode(obs[:, :2]))[0].numpy()
    angle = np.degrees(np.arctan2(out[1], out[0]))
    angle = round(angle / 5) * 5 % 360

    def render(mask, center, a):
        return (
            rotate(
                cv.resize(mask.astype("f"), None, fx=2, fy=2),
                center * 2 + 0.5,
                a,
                pt,
                im.shape[:2],
            )
            > 0.5
        )

    _, mask, center = template(bank, seen, out[2] > 0)
    prior = render(mask, center, angle)
    part, mask, center = template(bank, seen, False)
    angles = np.arange(0, 360, 5)
    scans = scan(im, pt, center * 2 + 0.5, len(seen) * 2, region, angles)
    x = features(scans, scaling)
    middle = np.array([(len(seen) - 1) / 2] * 2)
    error = np.array(
        [
            np.square(rotate(part, center, int(a), middle, seen.shape) - seen).sum()
            for a in angles
        ]
    )
    scores = {
        "signal": strength(x).flatten().numpy(),
        "learned": net(x[:, 0]).flatten().numpy(),
    }
    scores.update(
        contrast=contrast(x).flatten().numpy(), angles=hard(x[:, 0]).flatten().numpy()
    )
    scores["narrow"] = local(narrow(x[:, 0])).flatten().numpy()
    scores["clean"] = strength(exclude_body(scans, x, cut)).flatten().numpy()
    outputs = {"network": prior}
    info = []
    for name, value in scores.items():
        best = value.argmax()
        info.extend(
            [
                int(angles[best]),
                round(float(value[best]), 3),
                round(float(error[best]), 2),
            ]
        )
        proposal = render(mask, center, int(angles[best]))
        outputs[name] = proposal if value[best] >= thresholds[name] else prior
        fit = value - error / seen.sum() * (value.max() - value.min())
        idx = fit.argmax()
        outputs[name + "_fit"] = (
            render(mask, center, int(angles[idx]))
            if value[idx] >= thresholds[name]
            else prior
        )
    return outputs, info


def exclude_body(patches, x, cut):
    """Suppress strong color belonging to a neighboring component before scoring."""
    body = torch.from_numpy(np.ptp(patches, axis=-1) > cut)
    return x.masked_fill(body[:, :, None], 0)

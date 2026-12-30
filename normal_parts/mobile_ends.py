"""Learn which end of an elongated part normally carries a wider attachment."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .logical_scan_check import count
from .mobile_counts import GROUPS, discover, gray, read
from .mobile_pitch import proportions
from .mobile_ridge import lines
from .mobile_spectrum import discover as elongated
from .mobile_spectrum import margins
from .mobile_surround import templates


def strips(im, margin):
    for length, (x, y, a, b), view in lines(im, margin):
        u = np.array([a - x, b - y]) / length
        v = np.array([-u[1], u[0]])
        profile = view.mean(1)
        k = np.argmax(np.convolve(profile, np.ones(11) / 11, "valid")[8:33]) + 13
        if (
            profile[k - 4 : k + 5].mean() < 128
            or min(profile[k - 11], profile[k + 11]) > 110
        ):
            continue
        center = np.array([(x + a) / 2, (y + b) / 2]) + (k - 25) * v
        grid = (
            center
            + np.arange(-190, 191)[:, None] * u
            + np.arange(-25, 26)[:, None, None] * v
        )
        z = cv.remap(im, grid.astype("f"), None, cv.INTER_LINEAR)
        active = cv.blur(z[21:30], (5, 9))[4] > 110
        left = right = 190
        while left > 0 and active[left - 1]:
            left -= 1
        while right < 380 and active[right + 1]:
            right += 1
        if right - left < 55 or not left or right == 380:
            continue
        yield center + (left - 190) * u, u, right - left, z, left


def ends(row):
    _a, _u, w, z, l = row
    return np.stack([z[:, l : l + 48], z[:, l + w - 47 : l + w + 1][:, ::-1]])


def code(e):
    return (
        np.stack([cv.resize(x, (8, 9), interpolation=cv.INTER_AREA) for x in e])
        .reshape(-1, 72)
        .astype("f")
        / 255
    )


@torch.random.fork_rng(devices=[])
def fit_ends(rows, modes, seed):
    x = np.array(
        [
            code(ends(r))
            for rs in rows
            for r in rs
            if min(abs(r[2] - m * 2) for m in modes) <= 4
        ]
    )
    if len(x) < 12:
        return None
    delta = x[:, 0].mean(1) - x[:, 1].mean(1)
    valid = abs(delta) > 0.055
    if valid.sum() < 12:
        return None
    x = torch.tensor(x[valid].reshape(-1, 72))
    y = torch.tensor(np.stack([delta > 0, delta < 0], 1)[valid].reshape(-1, 1)).float()
    torch.manual_seed(seed)
    net = torch.nn.Sequential(
        torch.nn.Linear(72, 24), torch.nn.ReLU(), torch.nn.Linear(24, 1)
    )
    opt = torch.optim.Adam(net.parameters(), lr=0.02)
    for _ in range(120):
        loss = torch.nn.functional.binary_cross_entropy_with_logits(net(x), y)
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net


@torch.no_grad()
def locate(rows, net, modes, ratio):
    length, _width = ratio[:2] * ratio[2]
    candidates = []
    for row in rows:
        a, u, w, _, _ = row
        # A part can be shorter than a learned mode by about one attachment.
        if min(abs(w - 2 * m) for m in modes) < length * 0.45:
            continue
        if not any(0.55 * length < 2 * m - w < 1.8 * length for m in modes):
            continue
        scores = net(torch.tensor(code(ends(row)))).numpy().ravel()
        if scores.max() >= 0:
            continue
        b = a + w * u
        for c, d, v, other in candidates:
            if (
                u @ v > -0.98
                or max(np.linalg.norm(a - d), np.linalg.norm(b - c)) > ratio[2] * 0.5
            ):
                continue
            logits = (scores + other[::-1]) / 2
            direction = (u - v) / np.linalg.norm(u - v)
            return (
                float(-logits.max()),
                [(a + d) / 2, (b + c) / 2],
                direction,
                int(logits.argmax()),
            )
        candidates.append((a, b, u, scores))
    return None


def masks(shape, match, ratio):
    _, points, u, which = match
    length, width = ratio[:2] * ratio[2]
    angle = float(np.degrees(np.arctan2(u[1], u[0])))
    result = []
    for j, p in enumerate(points):
        center = p + (2 * j - 1) * u * length / 2
        m = np.zeros(shape, "B")
        corners = cv.boxPoints((tuple(center), (float(length), float(width)), angle))
        cv.fillConvexPoly(m, np.int32(np.rint(corners)), 1)
        result.append(m > 0)
    return result[which], result[0] | result[1]


def train_ends(root):
    paths = sorted(root.glob("train/good/*.png"))
    spec = discover(np.stack([gray(p) for p in paths[:64]]))
    if spec[0] < 0.6:
        return None
    train = np.stack([gray(p) for p in paths])
    found = elongated(train, spec)
    if found is None:
        return None
    level, modes, pairs = found
    ratio = proportions(templates(train, pairs), level)
    if ratio is None:
        return None

    def load(p):
        return cv.cvtColor(read(p), cv.COLOR_BGR2GRAY)

    raw = [load(p) for p in paths]
    margin = margins(train, raw, spec, radius_scale=2)
    if margin is None:
        return None
    rows = [list(strips(im, margin)) for im in raw]
    nets = {seed: fit_ends(rows, modes, seed) for seed in (42, 7)}
    if any(n is None for n in nets.values()):
        return None
    return level, modes, ratio, load, margin, nets


def collect(root):
    fit = train_ends(root)
    if fit is None:
        return None
    _, modes, ratio, load, margin, nets = fit
    result = {seed: {"limit": 0.0, "images": {}} for seed in nets}
    for path in sorted(root.glob("validation/good/*.png")):
        rs = list(strips(load(path), margin))
        for seed, net in nets.items():
            match = locate(rs, net, modes, ratio)
            if match:
                result[seed]["limit"] = max(result[seed]["limit"], match[0])
    for g in GROUPS:
        for path in sorted((root / "test" / g).glob("*.png")):
            im = load(path)
            rs = list(strips(im, margin))
            for seed, net in nets.items():
                match = locate(rs, net, modes, ratio)
                if match is None or match[0] <= result[seed]["limit"]:
                    continue
                predictions = masks(im.shape, match, ratio)
                truth = (
                    np.zeros_like(im, bool)
                    if g == "good"
                    else load_mask(root, g, path, im.shape)
                )
                result[seed]["images"][g + "/" + path.stem] = [
                    match[0],
                    int(truth.sum()),
                    [count(m, truth)[1:] for m in predictions],
                ]
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    args = parser.parse_args()
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    print(json.dumps({p.name: collect(p) for p in args.roots}, allow_nan=False))

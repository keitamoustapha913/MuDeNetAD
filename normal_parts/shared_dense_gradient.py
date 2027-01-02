"""Measure color variation along each learned length and locate simulated shifts."""

import cv2 as cv
import numpy as np
import torch
from torch import nn

from . import shared_thread_damage as thread


def view(image, pose):
    x = np.arange(-16, 168)
    y = np.arange(-16, 17)[:, None]
    axis = pose.axis
    coords = (
        pose.origin + x[:, None] * axis + y[:, :, None] * np.array([-axis[1], axis[0]])
    )
    return cv.remap(image, coords.astype("f"), None, cv.INTER_LINEAR)


def profile(crop):
    b, g, r = crop[6:27].astype("f").mean(0).T
    return np.stack([r - b, g - (r + b) / 2])


def extremes(values, end):
    sections = (
        np.lib.stride_tricks.sliding_window_view(values[:, 34 : end + 8], 20, axis=1)[
            :, ::4
        ]
        .mean(-1)
        .T
    )
    distances = np.linalg.norm(sections[:, None] - sections[None, :], axis=-1)
    i, j = np.unravel_index(distances.argmax(), distances.shape)
    return float(distances[i, j]), sections[[i, j]]


def contrast(values, end):
    return extremes(values, end)[0]


@torch.random.fork_rng(devices=[])
def train(rows, seed, steps=400):
    torch.manual_seed(seed)
    x = torch.tensor(np.stack([v for v, _ in rows])) / 10
    ends = torch.tensor([e for _, e in rows])
    net = nn.Sequential(
        nn.Conv1d(3, 24, 7, padding=3),
        nn.SiLU(),
        nn.Conv1d(24, 16, 7, padding=9, dilation=3),
        nn.SiLU(),
        nn.Conv1d(16, 1, 7, padding=3),
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.004)
    d = torch.arange(x.shape[-1])
    for _ in range(steps):
        ids = torch.randint(len(x), (32,))
        stop = ends[ids, None] + 16
        active = (d >= 32) & (d < stop)
        center = 32 + torch.rand(len(ids), 1) * (stop - 32)
        width = 8 + torch.rand(len(ids), 1) * 24
        alpha = ((width - abs(d - center)) / 5 + 0.5).clamp(0, 1) * active
        shift = nn.functional.normalize(torch.randn(len(ids), 2), dim=1) * (
            1 + torch.rand(len(ids), 1) * 3
        )
        edited = x[ids] + shift[:, :, None] * alpha[:, None]
        pred = net(torch.cat([edited, active[:, None]], 1))[:, 0]
        loss = nn.functional.binary_cross_entropy_with_logits(pred, alpha)
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.requires_grad_(False)


def outline(values, end, net):
    active = (np.arange(values.shape[1]) >= 32) & (
        np.arange(values.shape[1]) < end + 16
    )
    data = torch.tensor(np.vstack([values / 10, active]).astype("f"))
    scores = net(data[None])[0, 0].numpy()
    # Assign the two extreme colors to opposite sides of a single change point.
    _, colors = extremes(values, end)
    dist = np.linalg.norm(values.T[:, None] - colors[None], axis=-1)
    split = np.cumsum((dist[:, 0] - dist[:, 1]) * active).argmin() + 1
    halves = [
        active & (np.arange(len(active)) < split),
        active & (np.arange(len(active)) >= split),
    ]
    confidence = [scores[half].mean() if half.any() else -np.inf for half in halves]
    for name, keep in [
        ("network", active & (scores > 0)),
        ("split", halves[np.argmax(confidence)]),
    ]:
        mask = np.zeros((33, len(active)), "B")
        mask[6:27, keep] = 1
        yield name, mask


def compare(rows, nt, held, prior, seed):
    training = [(v, e) for pair in rows[:nt] for _, e, v in pair]
    net = train(training, seed)
    limits = {}
    for pair in rows[:held]:
        for _, e, v in pair:
            limits[e] = max(limits.get(e, 0), contrast(v, e))
    outputs = {k: list(prior) for k in ("global", "conditional", "network", "split")}
    for i, (pair, old) in enumerate(zip(rows[held:], prior, strict=True)):
        if old.any():
            continue
        for pose, end, values in pair:
            score = contrast(values, end)
            if score <= limits.get(end, np.inf):
                continue
            block = np.zeros_like(pose.crop)
            block[6:27, 32 : end + 16] = 1
            full = thread.project(pose, block, old.shape)
            if score > max(limits.values()):
                outputs["global"][i] = outputs["global"][i] | full
            outputs["conditional"][i] = outputs["conditional"][i] | full
            for name, patch in outline(values, end, net):
                outputs[name][i] = outputs[name][i] | thread.project(
                    pose, patch, old.shape
                )
    return limits, outputs

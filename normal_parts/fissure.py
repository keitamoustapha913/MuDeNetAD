"""Learn a pixel mask from simulated breaks across normal reference patches."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .mould import encode


def simulate(x):
    n = len(x)
    a = torch.rand(n, 1, 1) * np.pi
    y, u = torch.meshgrid(torch.arange(-16, 16), torch.arange(-16, 16), indexing="ij")
    along = y * a.cos() + u * a.sin() + torch.randn(n, 1, 1) * 4
    across = u * a.cos() - y * a.sin() + torch.randn(n, 1, 1) * 3
    bend = F.interpolate(torch.randn(n, 1, 6, 6), size=(32, 32), mode="bilinear")[:, 0]
    width = 0.45 + torch.rand(n, 1, 1).square() * 12
    length = 4 + torch.rand(n, 1, 1) * 27
    d = ((along / length).square() + ((across + bend) / width).square()).sqrt()
    mask = ((1 - d) * width + 0.5).clamp(0, 1)
    shade = mask * (0.3 + 0.7 * torch.rand(n, 1, 1))
    out = x.clone()
    out[:, 0] += shade * (torch.rand(n, 1, 1) * 60 - x[:, 0])
    return out, mask


def network():
    return nn.Sequential(
        nn.Conv2d(4, 12, 3, padding=1),
        nn.SiLU(),
        nn.Conv2d(12, 12, 3, padding=1),
        nn.SiLU(),
        nn.Conv2d(12, 12, 3, padding=2, dilation=2),
        nn.SiLU(),
        nn.Conv2d(12, 12, 3, padding=1),
        nn.SiLU(),
        nn.Conv2d(12, 1, 1),
    ).to(memory_format=torch.channels_last)


def overlap_loss(logits, target):
    p = logits.sigmoid()
    hit = (p * target).sum((1, 2))
    return (1 - (2 * hit + 1) / (p.sum((1, 2)) + target.sum((1, 2)) + 1)).mean()


def fit(rows, seed, *, overlap=True, weight=1.0):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        data = torch.from_numpy(rows)
        model = network()
        opt = torch.optim.AdamW(model.parameters(), lr=0.004)
        for step in range(650):
            if step == 550:
                opt.param_groups[0]["lr"] = 0.001
            x = data[torch.randint(len(data), (24,))]
            target = torch.zeros_like(x[:, 0])
            x[8:], target[8:] = simulate(x[8:])
            logits = model(encode(x).contiguous(memory_format=torch.channels_last))[
                :, 0
            ]
            loss = F.binary_cross_entropy_with_logits(
                logits, target, pos_weight=torch.tensor(weight)
            )
            if overlap:
                loss = loss + overlap_loss(logits, target)
            opt.zero_grad()
            loss.backward()
            opt.step()
        return model.eval()


@torch.no_grad()
def scores(nets, x):
    inp = encode(x)
    return torch.stack([net(inp)[:, 0].sigmoid() for net in nets]).mean(0)


def validation(ref, images):
    from .mould import gray, patches

    rng = np.random.default_rng(17)
    batch = []
    for im in images:
        v = gray(im)
        batch.append(patches(ref, v, rng.integers(v.shape, size=(4, 2))))
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(17)
        return simulate(torch.from_numpy(np.concatenate(batch)))


def calibration(nets, batch):
    x, mask = batch
    target = mask > 0.5
    output = scores(nets, x)
    result = []
    for threshold in np.arange(1, 20) / 20:
        pred = output > threshold
        hit = (target & pred).sum((1, 2))
        area = target.sum((1, 2)) + pred.sum((1, 2))
        result.append(float((2 * hit / area.clamp_min(1)).mean()))
    return result


def cutoff(curve):
    return float((np.argmax(curve) + 1) / 20)


def field(nets, ref, image):
    from .mould import gray

    x = torch.from_numpy(np.stack([gray(image), *ref])[None])
    return scores(nets, x)[0].numpy()


def outline(prob, point, threshold):
    import cv2 as cv

    y, x = point
    sl = np.s_[max(0, y - 3) : y + 4, max(0, x - 3) : x + 4]
    _, labels = cv.connectedComponents(np.uint8(prob > threshold))
    j = labels[sl].flat[prob[sl].argmax()]
    return (labels == j) & (j > 0)


def predict(nets, detector, ref, cut, image, prior):
    from .mould import evidence, select

    if prior.any():
        return prior
    pts, values = evidence(detector, ref, image)
    j = select(values, cut, margin=0.25)
    if j is None:
        return prior
    return outline(field(nets, ref, image), pts[j], 0.5)

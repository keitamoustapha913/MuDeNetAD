"""Recognize local breaks against normal appearance and variation."""

import cv2 as cv
import numpy as np
import torch
from torch import nn


def gray(image):
    return cv.cvtColor(image, cv.COLOR_BGR2GRAY).astype("f")


def reference(images):
    x = np.stack([gray(im) for im in images])
    return x.mean(0), x.std(0)


def candidates(ref, v):
    mu, sd = ref
    z = (mu - v) / (sd + 2)
    f = cv.blur(np.maximum(z, 0), (7, 7)) / (cv.blur(sd, (7, 7)) + 2)
    peaks = np.where((f == cv.dilate(f, np.ones((21, 21), "B"))) & (f > 0))
    idx = f[peaks].argsort()[::-1][:12]
    return np.stack([a[idx] for a in peaks], 1), f


def patches(ref, v, coords):
    y, x = coords.T
    i = np.arange(-16, 16)
    row = (y[:, None, None] + i[None, :, None]).clip(0, v.shape[0] - 1)
    col = (x[:, None, None] + i[None, None, :]).clip(0, v.shape[1] - 1)
    return np.stack([a[row, col] for a in (v, *ref)], 1)


def examples(ref, images):
    rng = np.random.default_rng(42)
    rows = []
    for im in images[::3]:
        v = gray(im)
        pts, _ = candidates(ref, v)
        random = rng.integers(v.shape, size=(12, 2))
        rows.append(patches(ref, v, np.vstack([pts, random])))
    return np.concatenate(rows)


def encode(x):
    v, mu, sd = x.unbind(1)
    return torch.stack(
        [v / 128 - 1, mu / 128 - 1, sd / 32, ((mu - v) / (sd + 2)).clamp(-40, 40) / 10],
        1,
    )


def practice(x):
    n = len(x)
    a = torch.rand(n, 1, 1) * np.pi
    y, xs = torch.meshgrid(torch.arange(-16, 16), torch.arange(-16, 16), indexing="ij")
    u = y * a.cos() + xs * a.sin()
    v = xs * a.cos() - y * a.sin()
    width = torch.rand(n, 1, 1) * 7 + 1
    length = torch.rand(n, 1, 1) * 25 + 4
    noise = nn.functional.interpolate(
        torch.randn(n, 1, 5, 5), size=(32, 32), mode="bilinear"
    )[:, 0]
    mask = (u / length).square() + ((v + noise) / width).square() < 1
    alpha = (torch.rand(n, 1, 1) * 0.7 + 0.3) * mask
    x = x.clone()
    x[:, 0] += alpha * (torch.rand(n, 1, 1) * 60 - x[:, 0])
    return x


def fit(rows, seed):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        data = torch.from_numpy(rows)
        model = nn.Sequential(
            nn.Conv2d(4, 12, 5, 2, 2),
            nn.SiLU(),
            nn.Conv2d(12, 16, 3, 2, 1),
            nn.SiLU(),
            nn.Conv2d(16, 16, 3, 2, 1),
            nn.SiLU(),
            nn.Flatten(),
            nn.Linear(256, 1),
        ).to(memory_format=torch.channels_last)
        opt = torch.optim.AdamW(model.parameters(), lr=0.004)
        for _ in range(500):
            x = data[torch.randint(len(data), (64,))]
            x[32:] = practice(x[32:])
            z = model(encode(x).contiguous(memory_format=torch.channels_last)).flatten()
            loss = nn.functional.binary_cross_entropy_with_logits(
                z, (torch.arange(64) >= 32).float()
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
        return model.eval()


@torch.no_grad()
def evidence(net, ref, image):
    v = gray(image)
    pts, f = candidates(ref, v)
    if not len(pts):
        return pts, np.empty((0, 2))
    scores = net(encode(torch.from_numpy(patches(ref, v, pts)))).flatten().numpy()
    return pts, np.stack([f[tuple(pts.T)], scores], 1)


def outline(ref, image, pt, threshold=3):
    mu, sd = ref
    z = (mu - gray(image)) / (sd + 2)
    binary = np.uint8(z > threshold)
    closed = cv.morphologyEx(binary, cv.MORPH_CLOSE, np.ones((3, 3), "B"))
    _, labels = cv.connectedComponents(closed)
    y, x = pt
    sl = np.s_[max(0, y - 3) : y + 4, max(0, x - 3) : x + 4]
    target = labels[sl].flat[z[sl].argmax()]
    return (labels == target) & (target > 0)


def calibrate(net, ref, val):
    return np.max([evidence(net, ref, im)[1].max(0, initial=0) for im in val], axis=0)


def select(values, cut, mode="both", margin=0):
    if not len(values):
        return None
    scaled = (values - cut) / np.maximum(cut, 1e-6)
    score = {"both": scaled.min(1), "neural": scaled[:, 1], "contrast": scaled[:, 0]}[
        mode
    ]
    return int(score.argmax()) if score.max() > margin else None


def predict(net, ref, cut, image, prior):
    if prior.any():
        return prior
    pts, values = evidence(net, ref, image)
    j = select(values, cut, margin=0.25)
    return prior if j is None else outline(ref, image, pts[j])

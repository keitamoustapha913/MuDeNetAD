"""Learn to recognize thin insertions from color profiles across detected edges."""

import cv2 as cv
import numpy as np
import torch

from . import site_thread


def profiles(im, a):
    """Sample along each edge, retaining color and variability across its width."""
    if not len(a):
        return np.empty((0, 8, 21), "f")
    d = a[:, 2:] - a[:, :2]
    u = d / site_thread.length(a)[:, None]
    n = np.column_stack([-u[:, 1], u[:, 0]])
    xy = (
        a[:, None, None, :2]
        + d[:, None, None, :]
        * np.linspace(0.025, 0.975, 32, dtype="f")[None, :, None, None]
        + n[:, None, None, :] * np.arange(-10, 11, dtype="f")[None, None, :, None]
    )
    z = (
        cv.remap(
            im,
            xy.reshape(-1, 21, 2),
            None,
            cv.INTER_LINEAR,
            borderMode=cv.BORDER_REFLECT,
        )
        .reshape(-1, 32, 21, 3)
        .astype("f")
    )
    avg = z.mean(1)
    return (
        np.concatenate(
            [
                (avg - 128) / 64,
                np.log1p(z.std(1)) - 2,
                np.log1p(abs(np.diff(z, axis=1)).mean((1, 3)))[:, :, None] - 2,
                np.broadcast_to(
                    np.log(site_thread.length(a) / 32)[:, None, None], (len(a), 21, 1)
                ),
            ],
            axis=2,
        )
        .transpose(0, 2, 1)
        .copy()
    )


def training(images, rng):
    healthy = []
    fake = []
    for i, im in enumerate(images):
        healthy.append(profiles(im, site_thread.segments(im)))
        if i % 2 == 0:
            alt, ends, width = site_thread.insert(im, rng)
            lines = site_thread.segments(alt)
            fake.append(profiles(alt, lines[site_thread.matching(lines, ends, width)]))
    return np.concatenate(healthy), np.concatenate(fake)


def fit_profile(data, seed, steps=800):
    """Draw equal numbers of normal edges from every collection per update."""
    nn = torch.nn
    clean = [torch.from_numpy(a) for a, b in data]
    fake = torch.from_numpy(np.concatenate([b for a, b in data]))
    if not len(fake) or any(not len(a) for a in clean):
        raise ValueError(
            "Need healthy edges in every collection and synthetic edges in the pool"
        )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(168, 64),
            nn.SiLU(),
            nn.Linear(64, 24),
            nn.SiLU(),
            nn.Linear(24, 1),
            nn.Flatten(0),
        )
        opt = torch.optim.AdamW(net.parameters(), lr=0.003)
        for _ in range(steps):
            x = torch.cat([a[torch.randint(len(a), (128,))] for a in clean])
            y = fake[torch.randint(len(fake), (128,))]
            loss = nn.functional.softplus(torch.cat([net(x), -net(y)])).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
    return net.eval()


@torch.no_grad()
def response_profile(net, v):
    return np.concatenate(
        [net(chunk).numpy() for chunk in torch.from_numpy(v).split(4096)]
    )


def calibrate(net, healthy):
    """Use only the training and validation edges from this collection."""
    scores = response_profile(net, healthy)
    if not len(scores):
        raise ValueError("Calibration requires healthy edges")
    return max(0.0, float(scores.max()))


def outline(image, lines, scores, limit, strip_net):
    """Let even a single strong edge initialize the existing outline model."""
    from . import site_strand

    prior = np.zeros(image.shape[:2], bool)
    if not len(scores) or scores.max() <= limit:
        return prior
    trace = site_thread.trace(lines, scores.argmax(), prior.shape, scores)
    return site_strand.options(None, strip_net, image, prior, trace)[-1]


def measure(image, ends, width, mask):
    truth = np.zeros(image.shape[:2], "B")
    cv.line(truth, *ends, 1, width)
    return 200 * (mask & truth).sum() / (mask.sum() + truth.sum())

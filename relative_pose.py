"""Learn translation from changes between healthy pairs, without assuming centered products."""

import cv2 as cv
import numpy as np
import torch
from torch import nn


def projection(image):
    low = np.minimum.reduce(cv.split(image))
    high = np.maximum.reduce(cv.split(image))
    color = (high - low).astype("f")
    gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY).astype("f")
    gradient = cv.magnitude(
        cv.Sobel(gray, cv.CV_32F, 1, 0), cv.Sobel(gray, cv.CV_32F, 0, 1)
    )
    planes = [
        gray,
        low.astype("f"),
        color,
        color**2,
        gradient,
        abs(gray - cv.blur(gray, (9, 9))),
    ]
    result = []
    for axis in (0, 1):
        avg = np.column_stack(
            [cv.reduce(v, axis, cv.REDUCE_AVG).ravel() for v in planes]
        )
        square = np.column_stack(
            [cv.reduce(v * v, axis, cv.REDUCE_AVG).ravel() for v in planes]
        )
        result.append(
            np.column_stack([avg, np.sqrt(np.maximum(0, square - avg * avg))])
        )
    return result


def responses(view, ref, radius):
    if view.shape != ref.shape or not 0 < radius < (len(ref) - 1) / 2:
        raise ValueError("Need matching profiles with a nonempty reference interior")
    result = []
    for a, b in zip(view.T, ref.T, strict=True):
        t = b[radius:-radius]
        result.append(
            cv.matchTemplate(a[:, None], t[:, None], cv.TM_CCOEFF_NORMED).ravel()
            if np.ptp(t) > 0
            else np.zeros(2 * radius + 1, "f")
        )
    return np.stack(result, -1)


def positions(scores):
    middle = scores.shape[-1] // 2
    return np.where(np.ptp(scores, axis=-1) > 0, scores.argmax(-1) - middle, 0)


def choose(pairs, delta):
    predicted = positions(pairs.transpose(0, 1, 3, 2))
    error = abs(predicted[:, 1] - predicted[:, 0] - delta[:, None])
    return int(error.mean(0).argmin())


def agreement(logits, delta):
    # Sum the probabilities of all position pairs consistent with the known shift.
    i = torch.arange(logits.size(-1))[None, :] + delta[:, None]
    valid = (i >= 0) & (i < logits.size(-1))
    logp = logits.log_softmax(-1)
    shifted = logp[:, 1].gather(1, i.clamp(0, logits.size(-1) - 1))
    return -torch.logsumexp(
        (logp[:, 0] + shifted).masked_fill(~valid, -torch.inf), dim=1
    ).mean()


@torch.random.fork_rng(devices=[])
def learn(pairs, delta, seed):
    torch.manual_seed(seed)
    x = torch.from_numpy(pairs)
    y = torch.from_numpy(delta).long()
    net = nn.Sequential(nn.Linear(x.size(-1), 16), nn.SiLU(), nn.Linear(16, 1))
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.01)
    for _ in range(160):
        j = torch.randint(len(y), (24,))
        logits = net(x[j]).squeeze(-1)
        loss = agreement(logits, y[j])
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return net.eval()

"""Learn surface disruptions relative to a healthy appearance and edge envelope."""

import cv2 as cv
import numpy as np
import torch
from torch import nn


def statistics(ims):
    avg = np.mean(ims, 0, dtype="f")
    sq = np.zeros_like(avg)
    for im in ims:
        sq += (im - avg) ** 2
    return avg, np.sqrt(sq / len(ims))


def gradient(im):
    a = cv.cvtColor(im, cv.COLOR_BGR2GRAY).astype("f")
    return cv.magnitude(cv.Sobel(a, -1, 1, 0), cv.Sobel(a, -1, 0, 1))


def gradient_fit(train, k=5):
    g = np.zeros(train.shape[1:3], "f")
    for v in train:
        np.maximum(g, gradient(v), out=g)
    return cv.dilate(g, np.ones((k, k), "B"))


def deviation(im, avg, std):
    z = (im - avg) / (std + 5)
    return np.sqrt(np.mean(z**2, axis=2))


def features(batch, mean, std):
    delta = (batch - mean) / (std + 5)
    return np.concatenate(
        [np.arcsinh(delta), mean / 128 - 1, np.log1p(std) / 2 - 1], axis=-1
    ).astype("f")


@torch.random.fork_rng(devices=[])
def learn(images, avg, std, seed, steps=400):
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    net = nn.Sequential(
        nn.Conv2d(9, 12, 3, padding=1),
        nn.SiLU(),
        nn.Conv2d(12, 12, 3, padding=2, dilation=2),
        nn.SiLU(),
        nn.Conv2d(12, 8, 3, padding=3, dilation=3),
        nn.SiLU(),
        nn.Conv2d(8, 1, 1),
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.004)
    centers = np.argwhere(std.mean(2) < np.quantile(std.mean(2), 0.35))
    if not centers.size:
        return None
    centers = centers.clip(20, np.array(avg.shape[:2]) - 20)
    for _ in range(steps):
        crops = []
        targets = []
        for j in range(12):
            y, x = centers[rng.integers(len(centers))]
            sl = np.s_[y - 20 : y + 20, x - 20 : x + 20]
            im = images[rng.integers(len(images))][sl].astype("f")
            mask = np.zeros((40, 40), "f")
            if j < 9:
                cnt = tuple(rng.integers(10, 31, 2))
                if j % 2:
                    cv.line(
                        mask,
                        cnt,
                        tuple(rng.integers(0, 40, 2)),
                        1,
                        int(rng.integers(1, 6)),
                    )
                else:
                    cv.ellipse(
                        mask,
                        cnt,
                        tuple(rng.integers(4, 17, 2)),
                        int(rng.integers(180)),
                        0,
                        360,
                        1,
                        -1,
                    )
                alpha = cv.GaussianBlur(mask, (7, 7), rng.uniform(0.5, 1.8))[..., None]
                im += (
                    alpha
                    * rng.uniform(0.25, 1)
                    * (rng.uniform(0, 255) if j % 3 else rng.uniform(0, 255, 3))
                    - alpha * im * 0.65
                )
                np.clip(im, 0, 255, out=im)
            crops.append(features(im, avg[sl], std[sl]))
            targets.append(mask)
        pred = net(torch.tensor(np.stack(crops)).permute(0, 3, 1, 2))[:, 0]
        loss = nn.functional.binary_cross_entropy_with_logits(
            pred, torch.tensor(np.stack(targets)), pos_weight=torch.tensor(3.0)
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net


def inference(im, avg, std, net):
    z = deviation(im, avg, std)
    nz = cv.blur(z, (3, 3)) > 4
    active = cv.dilate(nz.astype("B"), np.ones((17, 17), "B"))
    _, _, stats, _ = cv.connectedComponentsWithStats(active)
    result = np.zeros(z.shape, "f")
    with torch.no_grad():
        for x, y, w, h, _ in stats[1:]:
            sl = np.s_[y : y + h, x : x + w]
            inp = features(im[sl], avg[sl], std[sl])
            pred = net(torch.tensor(inp).permute(2, 0, 1)[None])[0, 0].sigmoid().numpy()
            result[sl] = np.maximum(result[sl], pred)
    return result * cv.dilate(nz.astype("B"), np.ones((5, 5), "B"))


def local(im, avg, std, net, grad):
    field = inference(im, avg, std, net)
    edge = gradient(im) / (grad + 20)
    fused = cv.blur(edge * cv.dilate(field, np.ones((5, 5), "B")), (7, 7))
    return field, fused


def outline(field, score, limit):
    _, labels = cv.connectedComponents((field > 0.5).astype("B"))
    pick = np.unique(
        labels[cv.dilate((score > limit).astype("B"), np.ones((9, 9), "B")) > 0]
    )
    return np.isin(labels, pick[pick > 0])


def calibrate(train, val):
    """Hold out alternating healthy views to measure edge variation at new sites."""
    grad = np.maximum(gradient_fit(train[1::2]), gradient_fit(val[::2]))
    limit = max(
        1.0, max(peak(im, grad) for batch in (train[::2], val[1::2]) for im in batch)
    )
    return grad, limit


def peak(image, grad):
    return cv.blur(gradient(image) / (grad + 20), (7, 7)).max()


def review(images, occupied):
    train, val, test = images
    if len(train) < 2 or len(val) < 2 or min(train.shape[1:3]) < 40:
        return {}
    grad, limit = calibrate(train, val)

    # Sigmoid probabilities cannot increase the edge score. Skip impossible alarms.

    candidates = [
        i
        for i, im in enumerate(test)
        if not occupied[i].all() and peak(im, grad) > limit
    ]
    if not candidates:
        return {}
    avg, std = statistics(train)
    if np.ptp(std.mean(2)) == 0:
        return {}
    changes = {}
    for j, seed in enumerate((42, 7)):
        net = learn(train, avg, std, seed)
        if net is None:
            continue
        for i in candidates:
            if occupied[i, j]:
                continue
            field, score = local(test[i], avg, std, net, grad)
            if score.max() > limit:
                mask = outline(field, score, limit)
                if mask.any():
                    changes[i, j] = mask
    return changes

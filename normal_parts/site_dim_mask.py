"""Learn faint part masks from synthetic, roughly aligned healthy examples."""

import cv2 as cv
import numpy as np
import torch


def features(x):
    d = x - cv.GaussianBlur(x, (15, 15), 3)
    return np.stack([(x - 80) / 50, d / 10, abs(d) / 10]).clip(-4, 4)


def generate(images, parts, patterns, seed):
    rng = np.random.default_rng(seed)
    for i, im in enumerate(images):
        center = np.array(im.shape[:2]) // 2
        y, x = np.clip(
            center + rng.integers(-80, 80, 2),
            [56, 112],
            np.array(im.shape[:2]) - [56, 112],
        )
        bg = cv.cvtColor(
            im[y - 56 : y + 56, x - 112 : x + 112], cv.COLOR_BGR2GRAY
        ).astype("f")
        k = i % 2
        p = patterns[k]
        u = parts[rng.integers(len(parts))][k].astype("f")
        # Aligned crops sample twice as far along the shaft as across it.
        angle = rng.normal(0, 6) + rng.integers(2) * 180
        mat = cv.getRotationMatrix2D((0, 0), angle, rng.uniform(0.9, 1.3))
        mat[:, 0] *= 2
        mat[:, 2] = (
            [112, 56]
            + rng.normal(0, [10, 6])
            - mat[:, :2] @ [np.where(p)[1].mean() + 7, 24]
        )
        mask = cv.warpAffine(p.astype("f"), mat, (224, 112))
        fg = cv.warpAffine(u, mat, (224, 112), borderMode=cv.BORDER_REPLICATE)
        img = bg + mask * rng.uniform(0.12, 0.48) * (fg - bg - rng.uniform(0, 125))
        yield (
            features(img.astype("f")),
            cv.resize(mask, (112, 56), interpolation=cv.INTER_AREA),
        )


def fit(data, seed, steps=250):
    from torch import nn

    x, y = [
        torch.tensor(np.stack(z), dtype=torch.float32) for z in zip(*data, strict=True)
    ]
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        layers = []
        c = 3
        for i, d in enumerate([1, 1, 2, 4, 8, 4, 2, 1]):
            layers.extend(
                [
                    nn.Conv2d(
                        c,
                        12,
                        5 if not i else 3,
                        stride=1 if i else 2,
                        padding=d if i else 2,
                        dilation=d,
                    ),
                    nn.SiLU(),
                ]
            )
            c = 12
        net = nn.Sequential(*layers, nn.Conv2d(12, 1, 1)).to(
            memory_format=torch.channels_last
        )
        opt = torch.optim.AdamW(net.parameters(), lr=0.004)
        for _ in range(steps):
            idx = torch.randint(len(x), (6,))
            logits = net(x[idx])[:, 0]
            loss = nn.functional.binary_cross_entropy_with_logits(logits, y[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
        return net.eval()


@torch.no_grad()
def probability(net, im, m):
    y, x = np.where(m)
    axis = np.linalg.eigh(np.cov([x, y]))[1][:, -1]
    angle = np.degrees(np.arctan2(axis[1], axis[0]))
    arr = []
    for offset in [-5, 0, 5, 175, 180, 185]:
        mat = cv.getRotationMatrix2D((0, 0), angle + offset, 1)
        mat[:, 2] = [112, 56] - mat[:, :2] @ [x.mean(), y.mean()]
        z = cv.warpAffine(
            cv.cvtColor(im, cv.COLOR_BGR2GRAY).astype("f"), mat, (224, 112)
        )
        prob = net(torch.tensor(features(z))[None]).sigmoid().numpy()[0, 0]
        arr.append(
            cv.warpAffine(
                cv.resize(prob, (224, 112)),
                cv.invertAffineTransform(mat),
                m.shape[::-1],
            )
        )
    return np.mean(arr, 0)


@torch.no_grad()
def calibrate(net, data):
    x, y = [
        torch.tensor(np.stack(z), dtype=torch.float32) for z in zip(*data, strict=True)
    ]
    probs = (
        net(x).sigmoid()[:, 0] + net(x.flip((2, 3))).sigmoid()[:, 0].flip((1, 2))
    ) / 2
    scores = {}
    for t in [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7]:
        z = probs > t
        gt = y > 0.5
        scores[t] = float(2 * (z & gt).sum() / (z.sum() + gt.sum()).clamp_min(1))
    return max(scores, key=scores.get)


def learn(train, validation, parts, patterns, seed):
    if (
        not len(train)
        or not len(validation)
        or not len(parts)
        or len(patterns) != 2
        or not all(p.any() for p in patterns)
        or any(
            im.shape[0] < 112 or im.shape[1] < 224
            for images in (train, validation)
            for im in images
        )
    ):
        return None
    net = fit(list(generate(train, parts, patterns, seed)), seed)
    # Keep the synthetic calibration examples fixed across training seeds.
    threshold = calibrate(net, list(generate(validation, parts, patterns, 103)))
    return net, threshold

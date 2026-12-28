"""Cross-predict attachment positions from opposite patches of a discovered pair."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch
from torch import nn

from .bridge import Bridge, ends, measure, polygon


def crops(im, boxes):
    views = []
    for i, (x, y, w, h) in enumerate(boxes):
        # Reflect the second end so both patches face the same direction.
        a = x + w if i == 0 else x
        yy, xx = np.mgrid[:48, :24].astype("f")
        xx = a + (1 - 2 * i) * ((xx + 0.5) / 24 - 0.25) * w
        yy = y + (yy + 0.5) / 48 * h
        views.append(cv.remap(im, xx, yy, cv.INTER_LINEAR))
    return np.stack(views)


def nearest_table(base, boxes):
    h = np.array([b[3] for b in boxes])
    return int(abs(base.heights[:, None] - h).sum(1).argmin())


def sample(im, boxes, base):
    cut = base.cut
    result = measure(im, boxes, cut)
    if result is None or result[1] is None:
        return None
    h = np.array([b[3] for b in boxes])
    y = np.array([b[1] for b in boxes])
    relative = (result[1] - y) / h
    label = nearest_table(base, boxes)
    table = base.pairs[label]
    idx = abs(table - relative).argmin(0)
    return crops(im, boxes), table[idx, np.arange(2)]


def logits(net, x):
    # Each crop is processed alone. Select the output head for its side.
    return (
        net(x.flatten(0, 1))
        .reshape(-1, 2, 2, 48)
        .diagonal(dim1=1, dim2=2)
        .transpose(1, 2)
    )


def fit(patches, targets, seed):
    x = torch.from_numpy(patches).float().permute(0, 1, 4, 2, 3) / 127.5 - 1
    y = torch.tensor(targets, dtype=torch.float32).flip(1)
    bins = (torch.arange(48) + 0.5) / 48
    target = (-0.5 * ((y[..., None] - bins) / 0.04).square()).softmax(-1)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        net = nn.Sequential(
            nn.Conv2d(3, 8, 5, (1, 2), 2),
            nn.SiLU(),
            nn.Conv2d(8, 12, 5, (1, 2), 2),
            nn.SiLU(),
            nn.Conv2d(12, 2, (5, 6), padding=(2, 0)),
        )
        opt = torch.optim.AdamW(net.parameters(), lr=0.004)
        for _ in range(350):
            idx = torch.randint(len(x), (16,))
            z = logits(net, x[idx])
            loss = -(z.log_softmax(-1) * target[idx]).sum(-1).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        return net.eval()


@torch.no_grad()
def predict(net, views):
    x = torch.from_numpy(views).float().permute(0, 1, 4, 2, 3) / 127.5 - 1
    z = logits(net, x)
    bins = (torch.arange(48) + 0.5) / 48
    return (z.softmax(-1) @ bins).flip(1).numpy()


def spread(boxes):
    a, b = boxes
    return b[0] + b[2] / 2 - a[0] - a[2] / 2


def outline(shape, boxes, observed, expected, margin):
    mask = np.zeros(shape, np.uint8)
    heights = np.array([b[3] for b in boxes])
    mid = np.array([b[1] for b in boxes]) + heights * (observed + expected) / 2
    extent = np.mean(heights * abs(expected - observed))
    polygon(mask, boxes[0][0] + boxes[0][2], boxes[1][0], *mid, (extent + margin) / 2)
    return mask.astype(bool)


@dataclass
class Cross:
    bridge: Bridge
    net: nn.Module
    threshold: float
    shuffled: nn.Module
    minimum: float

    @classmethod
    def learn(cls, train, val, seed):
        bridge = Bridge.learn(train, val, seed)
        if bridge is None:
            return None

        def collect(images):
            data = []
            spans = []
            for image in images:
                im = bridge.orient(image)
                boxes = ends(im, bridge.cut)
                if len(boxes) != 2:
                    continue
                spans.append(spread(boxes))
                item = sample(im, boxes, bridge)
                if item is not None:
                    data.append(item)
            return data, spans

        a, sa = collect(train)
        b, sb = collect(val)
        if not a or not b or len(sb) != len(val):
            return None
        x, y = map(np.stack, zip(*a, strict=True))
        net = fit(x, y, seed)
        shuffled = fit(x, np.random.default_rng(seed).permutation(y), seed)
        u, v = map(np.stack, zip(*b, strict=True))
        err = abs(predict(net, u) - v)
        limit = float(err.max())
        print(
            "opposite",
            seed,
            len(a),
            len(b),
            err.mean(),
            limit,
            min(sa + sb),
            flush=True,
        )
        return cls(bridge, net, limit, shuffled, min(sa + sb))

    def options(self, image, prior):
        base = self.bridge
        im = base.orient(image)
        boxes = ends(im, base.cut)
        opts = base.options(image)
        control = next(iter(opts.values()), prior)
        other = prior if "position" in opts else control
        global_alarm = not boxes or (
            len(boxes) == 2 and spread(boxes) < self.minimum * 0.75
        )
        neural = other
        mixed = other
        continuous = other
        if len(boxes) == 2 and (not opts or "position" in opts):
            item = sample(im, boxes, base)
            if item is not None:
                patch, observed = item
                expected = predict(self.net, patch[None])[0]
                table = base.pairs[nearest_table(base, boxes)]

                def draw(target):
                    m = outline(
                        im.shape[:2], boxes, observed, target, base.pitch + base.width
                    )
                    return m.T if base.axis else m

                if abs(expected - observed).max() > self.threshold:
                    continuous = draw(expected)

                def paired(pred):
                    target = table[abs(table - pred).argmin(0), np.arange(2)]
                    return draw(target) if np.all(target != observed) else other

                neural = paired(expected)
                mixed = paired(predict(self.shuffled, patch[None])[0])
        full = np.ones_like(prior) if global_alarm else None
        return [
            other,
            control,
            continuous,
            mixed,
            neural,
            full if global_alarm else control,
            full if global_alarm else neural,
        ]

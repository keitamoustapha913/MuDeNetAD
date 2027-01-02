"""Learn movable regions by contrasting plausible positions with distant patches."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch
from torch import nn

from . import shared_variants as variants


def discover(model, images):
    ids = variants.groups(images)
    means = np.stack([images[ids == i].mean(0) for i in np.unique(ids)])
    bright = means.max(3).min(0)
    hull = cv.convexHull(np.argwhere(model.region)[:, ::-1].astype("i"))
    inside = cv.fillConvexPoly(np.zeros_like(bright), hull, 1) > 0
    level = cv.threshold(bright[inside].astype("B"), 0, 255, cv.THRESH_OTSU)[0]
    mask = cv.morphologyEx(
        ((bright > level * 1.25) & inside).astype("B"),
        cv.MORPH_CLOSE,
        np.ones((7, 7), "B"),
    )
    stats = cv.connectedComponentsWithStats(mask)[2][1:]
    return stats[stats[:, 4] > 0.04 * inside.sum(), :4], inside


def features(im):
    x = im / 255
    gray = cv.cvtColor(x, cv.COLOR_BGR2GRAY)
    detail = abs(gray - cv.blur(gray, (5, 5)))
    return np.concatenate([x, detail[:, :, None] * 5], axis=2).transpose(2, 0, 1)


def train(images, boxes, seed):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        net = nn.Sequential(
            nn.Conv2d(4, 12, 3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(12, 16, 3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(16, 16, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(16, len(boxes), 3, padding=1),
        )
        tx = torch.tensor(np.stack(list(map(features, images))))
        y, x = np.indices(net(tx[:1]).shape[-2:])
        dist = torch.tensor(
            np.stack(
                [
                    np.maximum(abs(x * 4 - a - w / 2), abs(y * 4 - b - h / 2))
                    for a, b, w, h in boxes
                ]
            )
        )
        pos = dist <= 6
        neg = dist > 12
        opt = torch.optim.Adam(net.parameters(), lr=0.007)
        for _ in range(260):
            scores = net(tx[torch.randint(len(tx), (8,))])
            good = scores.masked_fill(~pos, -100).flatten(2).amax(2)
            bad = scores.masked_fill(~neg, -100).flatten(2).topk(4)[0]
            loss = (
                nn.functional.softplus(-good).mean()
                + nn.functional.softplus(bad).mean()
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
        return net.eval()


@torch.no_grad()
def locate(net, image):
    scores = net(torch.tensor(features(image))[None])[0].numpy()
    z = scores.reshape(len(scores), -1)
    y, x = np.unravel_index(z.argmax(1), scores.shape[1:])
    return np.stack([x, y], 1) * 4, z.max(1)


def error(image, template, a, b):
    h, w = template.shape[:2]
    window = image[max(0, b - 6) : b + h + 6, max(0, a - 4) : a + w + 4]
    return np.sqrt(
        max(0, cv.matchTemplate(window, template, cv.TM_SQDIFF).min()) / template.size
    )


@dataclass
class Placements:
    net: nn.Module
    boxes: np.ndarray
    inside: np.ndarray
    low: np.ndarray
    high: np.ndarray
    typical: np.ndarray
    templates: list
    limits: np.ndarray
    texture: np.ndarray
    body: np.ndarray
    model: variants.Variants

    @classmethod
    def learn(cls, model, images, valid, seed):
        if model is None:
            return None
        x = np.stack([variants.register(im)[0] for im in images])
        boxes, inside = discover(model, x)
        if len(boxes) < 2:
            return None
        net = train(x, boxes, seed)
        healthy = [*x, *(variants.register(im)[0] for im in valid)]
        points, scores = map(np.stack, zip(*(locate(net, im) for im in healthy)))
        if np.min(scores) <= 0:
            return None
        templates = [x[:, b : b + h, a : a + w].mean(0) for a, b, w, h in boxes]
        limits = np.array(
            [
                max(error(im, t, a, b) for im in healthy)
                for t, (a, b, _, _) in zip(templates, boxes)
            ]
        )
        texture = np.min(
            [
                [features(im)[3, b : b + h, a : a + w].mean() for a, b, w, h in boxes]
                for im in healthy
            ],
            axis=0,
        )
        contour = max(
            cv.findContours(
                model.region.astype("B"), cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE
            )[0],
            key=cv.contourArea,
        )
        body = cv.drawContours(np.zeros_like(inside, dtype="B"), [contour], 0, 1, -1)
        body = cv.morphologyEx(body, cv.MORPH_CLOSE, np.ones((9, 9), "B"))
        return cls(
            net,
            boxes,
            inside,
            points.min(0),
            points.max(0),
            np.median(points, 0),
            templates,
            limits,
            texture,
            body,
            model,
        )

    def surrounding(self, x):
        body = self.body.copy()
        for t, (a, b, w, h) in zip(self.templates, self.boxes):
            left = max(0, a - 4)
            top = max(0, b - 6)
            match = cv.matchTemplate(x, t, cv.TM_SQDIFF)
            dx, dy = cv.minMaxLoc(match[top : b + 7, left : a + 5])[2]
            body[top + dy : top + dy + h, left + dx : left + dx + w] = 0
        return body

    def options(self, image, prior):
        return self.registered(*variants.register(image), prior)

    def registered(self, x, shift, prior):
        """Score components on an aligned image and restore the original coordinates."""
        points, scores = locate(self.net, x)
        missing = scores < 0
        moved = ((points < self.low) | (points > self.high)).any(1) & ~missing
        flags = missing | moved
        empty = np.zeros_like(self.inside, dtype="B")
        raw = empty.copy()
        checked = empty.copy()
        for i in np.flatnonzero(flags):
            a, b, w, h = self.boxes[i]
            center = np.array([a + w / 2, b + h / 2])
            size = np.array([w, h])
            delta = points[i] - self.typical[i]
            observed = np.rint(center + delta).astype(int)
            # A second object elsewhere can outscore an intact component.
            if moved[i] and (
                np.any(observed < 0)
                or np.any(observed >= self.inside.shape[::-1])
                or not self.inside[observed[1], observed[0]]
            ):
                continue
            extent = (
                size
                + np.minimum(self.high[i] - self.low[i], 8)
                + 0.3 * (size.max() - size)
            )

            def paint(mask, c, dims):
                cv.rectangle(
                    mask,
                    np.rint(c - dims / 2).astype(int),
                    np.rint(c + dims / 2).astype(int),
                    1,
                    -1,
                )

            paint(raw, center, extent)
            if moved[i]:
                paint(raw, observed, size)
            if (
                np.all(flags)
                or error(x, self.templates[i], a, b) > self.limits[i]
                or (
                    missing[i]
                    and features(x)[3, b : b + h, a : a + w].mean()
                    < 0.5 * self.texture[i]
                )
            ):
                paint(checked, center, extent)
                if moved[i]:
                    paint(checked, observed, size)

        def restore(mask):
            if not mask.any():
                return prior
            return (
                cv.resize(
                    np.roll(mask, -np.array(shift), axis=(0, 1)),
                    prior.shape[::-1],
                    interpolation=cv.INTER_NEAREST,
                )
                > 0
            )

        placed = restore(checked)
        refined = placed
        complete = placed
        if not checked.any():
            broad = prior.mean() > 0.8 * self.model.region.mean()
            if broad:
                refined = complete = restore(self.surrounding(x))
            elif not flags.any():
                # A known component at the learned location can corroborate
                # a translated template even if the earlier classifier disagrees.
                g, _, t, d, e = self.model.scores(x)
                if g != t and d <= self.model.limit and e <= self.model.local_limit:
                    complete = restore(self.surrounding(x))
        return {
            "prior": prior,
            "raw": restore(raw),
            "placed": placed,
            "refined": refined,
            "complete": complete,
        }


@dataclass
class Inspector:
    base: variants.Inspector
    placements: Placements | None

    @classmethod
    def learn(cls, sources, images, valid, seed):
        base = variants.Inspector.learn(sources, images, valid, seed)
        return cls(base, Placements.learn(base.variants, images, valid, seed))

    def predict(self, image):
        prior = self.base.predict(image)
        return (
            prior
            if self.placements is None
            else self.placements.options(image, prior)["complete"]
        )

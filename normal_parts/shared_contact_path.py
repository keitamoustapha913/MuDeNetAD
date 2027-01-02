"""Check whether an unusual connection is misplaced, doubled or interrupted."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch
from torch import nn

from . import shared_attachment as attachment
from . import shared_repeat_pose as previous
from .linked import basis
from .shared_conduit import association


@dataclass
class View:
    boxes: np.ndarray
    positions: np.ndarray
    material: np.ndarray
    bounds: tuple
    color: np.ndarray
    profiles: np.ndarray
    patch: list


def observe(im, model, training=False):
    boxes = attachment.supports(im, *model.layout[:2])
    if len(boxes) != 2:
        return None
    sample = attachment.wire(im, boxes, model.width)
    if sample is None or not sample[0].any():
        return None
    material, _, (l, r) = sample
    color = np.median(im[:, l:r][material], 0)
    direction = color - color.mean()
    direction = direction / max(np.linalg.norm(direction), 1)
    q = attachment.scans(im, boxes, model.width)[:, model.net.index]
    positions = attachment.offset(q, model.width)
    d = round(model.thick)
    w = model.width
    profiles = []
    patches = []
    for j, box in enumerate(boxes):
        u, v = basis(box)
        u = u * (1 - 2 * j)
        x = np.arange(6 * d)
        y = np.arange(-round(w), round(w) + 1)
        coords = box[:2] + (w / 2 + x[:, None]) * u + y[:, None, None] * v
        z = cv.remap(im, coords.astype("f"), None, cv.INTER_LINEAR).astype("f")
        response = cv.blur(z @ direction.astype("f"), (3, max(1, round(d / 2)))).max(0)
        profiles.append(response / max(1, np.median(response[3 * d :])))
        if training:
            radius = round(w / 2)
            xy = (
                box[:2]
                + np.arange(-radius, radius + 1)[:, None] * u
                + (np.arange(-2 * d, 2 * d + 1)[:, None, None] + positions[j]) * v
            )
            patches.append(cv.remap(im, xy.astype("f"), None, cv.INTER_LINEAR))
    return View(
        boxes,
        positions,
        material,
        (l, r),
        color,
        np.stack(profiles).astype("f"),
        patches,
    )


def terminal(views):
    colors = np.stack([v.color for v in views for _ in v.patch])
    patches = np.stack([p for v in views for p in v.patch])
    field = association(colors, patches)
    _, _, stats, _ = cv.connectedComponentsWithStats((field > 0.3).astype("B"))
    if len(stats) < 2:
        return None
    x, y, w, h, _ = max(stats[1:], key=lambda s: s[4])
    return (
        np.array([[x, y], [x + w - 1, y], [x + w - 1, y + h - 1], [x, y + h - 1]])
        - np.array(field.shape[::-1]) // 2
    )


@torch.random.fork_rng(devices=[])
def train(profiles, d, seed):
    torch.manual_seed(seed)
    x = torch.tensor(profiles)
    net = nn.Sequential(
        nn.Conv1d(1, 12, 5, padding=2),
        nn.SiLU(),
        nn.Conv1d(12, 12, 5, padding=4, dilation=2),
        nn.SiLU(),
        nn.Conv1d(12, 1, 1),
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.009)
    for _ in range(180):
        sample = x[torch.randint(len(x), (32,))]
        start = torch.randint(0, d, (32, 1))
        stop = start + torch.randint(1, 3 * d + 1, (32, 1))
        ids = torch.arange(sample.shape[1])
        hidden = (ids >= start) & (ids < stop)
        changed = torch.where(hidden, sample * torch.rand(32, 1) * 0.5, sample)
        logits = net(changed[:, None])[:, 0]
        loss = nn.functional.binary_cross_entropy_with_logits(logits, hidden.float())
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval()


@torch.no_grad()
def scores(net, profiles, d):
    learned = net(torch.tensor(profiles)[:, None])[:, 0].numpy()
    direct = 0.5 - cv.blur(profiles, (max(1, d // 2), 1))
    return {"direct": direct[:, : 3 * d], "neural": learned[:, : 3 * d]}


def bridge(shape, view, side, stop, model, port):
    """Project the reliable opposite attachment into the interrupted side."""
    mask = np.zeros(shape, "B")
    box = view.boxes[side]
    u, v = basis(box)
    frame = np.stack([u * (1 - 2 * side), v])
    origin = box[:2] + view.positions[1 - side] * v
    x = model.width / 2
    h = model.thick / 2
    span = np.array([[x, -h], [x + stop, -h], [x + stop, h], [x, h]])
    for poly in [span, port]:
        cv.fillConvexPoly(mask, np.rint(origin + poly @ frame).astype("i"), 1)
    return mask > 0


def between(prior, bounds):
    l, r = bounds
    return prior[:, l:r].sum() * 2 >= prior.sum()


def descriptor(view):
    return np.column_stack([view.boxes[:, 3], view.positions])


@torch.random.fork_rng(devices=[])
def partners(views, width, seed):
    """Predict the opposite support's size and connection point on healthy pairs."""
    torch.manual_seed(seed)
    x = (
        torch.tensor(np.stack([descriptor(v) for v in views]), dtype=torch.float32)
        / width
    )
    net = nn.Sequential(
        nn.Linear(2, 32), nn.SiLU(), nn.Linear(32, 32), nn.SiLU(), nn.Linear(32, 2)
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.01)
    for _ in range(450):
        loss = nn.functional.mse_loss(net(x), x.flip(1))
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval()


def revise_sizes(view, refs, port, width, d, shape):
    """Align the two predicted supports by their connection points."""
    mask = np.zeros(shape, "B")
    l, r = view.bounds
    mask[:, l:r] = view.material
    edges = refs[:, 0, None] * np.array([-0.5, 0.5]) - refs[:, 1, None]
    for j, box in enumerate(view.boxes):
        u, v = basis(box)
        frame = np.stack([u * (1 - 2 * j), v])
        center = box[:2] + refs[j, 1] * v
        cv.fillConvexPoly(mask, np.rint(center + port @ frame).astype("i"), 1)
        for a, b in edges.T:
            if abs(a - b) > d:
                half = width / 2
                poly = np.array([[-half, a], [-half, b], [half, b], [half, a]])
                cv.fillConvexPoly(mask, np.rint(center + poly @ frame).astype("i"), 1)
    return mask > 0


@dataclass
class Contact:
    attachment: attachment.Attachment
    port: np.ndarray
    net: nn.Module
    limits: dict
    height: float
    span: int
    partner: nn.Module

    @classmethod
    def learn(cls, images, valid, seed):
        model = attachment.Attachment.learn(images, valid, seed)
        if model is None:
            return None
        views = [
            observe(np.rot90(im, model.turn), model, i < len(images))
            for i, im in enumerate([*images, *valid])
        ]
        if any(v is None for v in views):
            return None
        n = len(images)
        port = terminal(views[:n])
        if port is None:
            return None
        d = round(model.thick)
        profiles = np.concatenate([v.profiles for v in views])
        net = train(profiles[: 2 * n], d, seed)
        limits = {
            k: max(0.0, float(a.max())) for k, a in scores(net, profiles, d).items()
        }
        height = max(np.ptp(v.boxes[:, 3]) for v in views)
        span = min(v.material.shape[1] for v in views)
        return cls(
            model,
            port,
            net,
            limits,
            height,
            span,
            partners(views[:n], model.width, seed),
        )

    def options(self, image, prior):
        out = dict.fromkeys(
            (
                "prior",
                "unchecked",
                "measured",
                "partner",
                "distance",
                "path",
                "terminals",
                "surplus",
                "direct",
                "neural",
                "joint",
            ),
            prior,
        )
        model = self.attachment
        opts = dict(model.options(image))
        out["unchecked"] = opts.get("pair", prior)
        im = np.rot90(image, model.turn)
        v = observe(im, model)
        if v is None or v.material.shape[1] < self.span * 0.9:
            return out
        d = round(model.thick)
        if np.ptp(v.boxes[:, 3]) > self.height:
            measured = descriptor(v)
            if (
                np.ptp(measured[:, 0]) > self.height + d
                and abs(np.median(v.material.sum(0)) - d) < d / 2
            ):
                with torch.no_grad():
                    learned = (
                        self.partner(
                            torch.tensor(measured / model.width, dtype=torch.float32)
                        ).numpy()
                        * model.width
                    )
                for name, refs in [("measured", measured), ("partner", learned)]:
                    result = revise_sizes(
                        v, refs, self.port, model.width, d, im.shape[:2]
                    )
                    out[name] = np.rot90(result, -model.turn)
                out["joint"] = out["partner"]
            return out
        if not between(np.rot90(prior, model.turn), v.bounds):
            return out
        if "extra" in opts:
            # Require excess material across most of the gap, in two distinct runs.
            starts = np.diff(v.material.astype("i"), axis=0, prepend=0) > 0
            if (
                (starts.sum(0) >= 2).mean() > 0.75
                and 1.5 * d < np.median(v.material.sum(0)) <= 2 * model.upper
                and np.ptp(v.color) > model.floor / 2
            ):
                out["surplus"] = out["joint"] = opts["extra"]
            return out
        out["distance"] = opts.get("distance", prior)
        out["path"] = out["joint"] = opts.get("pair", prior)
        if "pair" in opts:
            mask = np.rot90(opts["pair"], model.turn).astype("B")
            for j, box in enumerate(v.boxes):
                u, across = basis(box)
                frame = np.stack([u * (1 - 2 * j), across])
                for position in v.positions:
                    poly = box[:2] + position * across + self.port @ frame
                    cv.fillConvexPoly(mask, np.rint(poly).astype("i"), 1)
            out["terminals"] = out["joint"] = np.rot90(mask > 0, -model.turn)
            return out
        if prior.any() or abs(v.positions).min() > model.width:
            return out
        for key, z in scores(self.net, v.profiles, d).items():
            side = int(z.max(1).argmax())
            if (
                z[side].max() <= self.limits[key]
                or abs(v.positions[1 - side]) > model.extreme * v.boxes[1 - side, 3]
            ):
                continue
            active = np.flatnonzero(z[side] > 0)
            stop = max(d, active[-1] + 1)
            mask = bridge(im.shape[:2], v, side, stop, model, self.port)
            out[key] = np.rot90(mask, -model.turn)
        out["joint"] = out["neural"]
        return out


@dataclass
class Inspector:
    base: previous.Inspector
    contact: Contact | None

    @classmethod
    def learn(cls, sources, images, valid, seed):
        return cls(
            previous.Inspector.learn(sources, images, valid, seed),
            Contact.learn(images, valid, seed),
        )

    def predict(self, image):
        prior = self.base.predict(image)
        return (
            prior
            if self.contact is None
            else self.contact.options(image, prior)["joint"]
        )

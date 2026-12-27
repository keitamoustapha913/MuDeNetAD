"""Discover recurring rectangular components and learn their appearance and motion."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch
from scipy.spatial.distance import cdist
from torch import nn

from .frame_offset import FrameOffset


def rects(im):
    g = cv.cvtColor(im, cv.COLOR_BGR2GRAY)
    e = cv.Canny(g, 20, 60)
    cs, _ = cv.findContours(e, cv.RETR_LIST, cv.CHAIN_APPROX_SIMPLE)
    return [
        cv.boundingRect(c)
        for c in cs
        if cv.contourArea(c) > im.shape[0] * im.shape[1] / 500
        and cv.contourArea(c) > np.prod(cv.minAreaRect(c)[1]) * 0.85
    ]


def candidates(im):
    result = []
    for r in sorted(rects(im), key=lambda a: -a[2] * a[3]):
        x, y, w, h = r
        c = np.array([x + w / 2, y + h / 2, w, h])
        if all(np.linalg.norm(c[:2] - v[:2]) > min(w, h) / 2 for v in result):
            result.append(c)
    return result


def discover_groups(rows, offsets):
    raw = []
    idx = []
    for i, (vs, o) in enumerate(zip(rows, offsets)):
        for r in vs:
            raw.append(r - np.r_[o, [0, 0]])
            idx.append(i)
    if not raw:
        return []
    a = np.stack(raw)
    idx = np.array(idx)
    groups = []
    while len(a):
        if len(a) < 0.6 * len(rows):
            break
        sizes = np.sqrt(a[:, 2] * a[:, 3]) * 0.5
        counts = np.concatenate(
            [
                (cdist(a[i : i + 128], a) < sizes[i : i + 128, None]).sum(1)
                for i in range(0, len(a), 128)
            ]
        )
        j = counts.argmax()
        keep = cdist(a[j : j + 1], a)[0] < sizes[j]
        if len(np.unique(idx[keep])) < 0.6 * len(rows):
            break
        groups.append((a[keep], idx[keep]))
        a = a[~keep]
        idx = idx[~keep]
    return groups


def appearance(im, r):
    x, y, w, h = r
    g = cv.getRectSubPix(im, (int(w), int(h)), (x, y))
    z = cv.cvtColor(
        cv.resize(g, (16, 16), interpolation=cv.INTER_AREA), cv.COLOR_BGR2GRAY
    ).astype("f")
    return np.r_[((z - z.mean()) / max(z.std(), 1)).ravel(), np.log(w / h) * 5].astype(
        "f"
    )


def fit_classifier(train, groups, offsets, seed):
    x = []
    y = []
    for k, (a, ids) in enumerate(groups):
        for r, i in zip(a, ids):
            x.append(appearance(train[i], r + np.r_[offsets[i], [0, 0]]))
            y.append(k)
    x = torch.tensor(np.stack(x))
    y = torch.tensor(y)
    torch.manual_seed(seed)
    net = nn.Sequential(
        nn.Linear(x.shape[1], 32), nn.SiLU(), nn.Linear(32, len(groups))
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.005)
    for _ in range(150):
        loss = nn.functional.cross_entropy(net(x), y)
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net


def classify(im, boxes, o, net, center):
    ps = []
    for r in boxes:
        if net is None:
            k = np.linalg.norm(np.log(r[2:] / center[:, 2:]), axis=1).argmin()
        else:
            k = int(net(torch.from_numpy(appearance(im, r))).argmax())
        if np.max(abs(np.log(r[2:] / center[k, 2:]))) > np.log(1.5):
            continue
        ps.append((k, r, r[:2] - center[k, :2] - o))
    return ps


def project(observations, centers, limit, minimum, padding, offset, shape):
    out = np.zeros(shape, bool)

    def draw(center, wh):
        x, y = np.maximum(0, np.rint(center - wh / 2).astype(int))
        u, v = np.maximum(0, np.rint(center + wh / 2).astype(int))
        out[y:v, x:u] = 1

    for k, r, d in observations:
        if not (abs(d) > limit[k]).any():
            continue
        if sum(i == k for i, *_ in observations) > 1:
            continue
        target = np.nonzero((abs(centers[:, :2] + offset - r[:2]) <= limit).all(1))[0]
        # A fragment over another component needs corroboration before declaring a swap.
        if len(target) and not (
            any(i in target and (abs(di) > limit[i]).any() for i, _, di in observations)
            or (r[2:] >= minimum[k]).all()
        ):
            continue
        for i in [k, *target]:
            draw(centers[i, :2] + offset, centers[i, 2:] + 2 * padding[i])
        draw(r[:2], r[2:])
    return out


def separated(centers, limits):
    """Reject ambiguous identities when healthy ranges of centers intersect."""
    xy = np.asarray(centers)[:, :2]
    reach = np.asarray(limits)
    if reach.shape != xy.shape or not np.isfinite(reach).all() or (reach < 0).any():
        raise ValueError("Invalid normal displacement limits")
    shared = (abs(xy[:, None] - xy[None, :]) <= reach[:, None] + reach[None, :]).all(2)
    return not np.triu(shared, 1).any()


@dataclass
class Panel:
    frame: FrameOffset
    centers: np.ndarray
    minimum: np.ndarray
    movement: np.ndarray
    padding: dict
    models: dict
    limits: dict

    @classmethod
    def learn(cls, train, val, seeds=(42, 7)):
        rows = [candidates(im) for im in train]
        if sum(bool(r) for r in rows) < 0.6 * len(train):
            return None
        frame = FrameOffset.learn(train)
        offsets = np.stack([frame.estimate(im) for im in train])
        groups = discover_groups(rows, offsets)
        if len(groups) < 2:
            return None
        centers = np.stack([np.median(a, 0) for a, _ in groups])
        minimum = np.stack([a[:, 2:].min(0) for a, _ in groups])
        delta = [
            abs(a[:, :2] - c[:2]) for (a, _), c in zip(groups, centers, strict=True)
        ]
        movement = np.stack([np.median(z, 0) for z in delta])
        padding = {
            str(q): np.stack([np.percentile(z, q, axis=0) for z in delta])
            for q in (95, 99)
        }
        padding["tight"] = np.zeros_like(movement)
        with torch.random.fork_rng(devices=[]):
            models = {str(s): fit_classifier(train, groups, offsets, s) for s in seeds}
        models["size"] = None
        limits = {key: np.stack([z.max(0) for z in delta]) for key in models}
        for im in val:
            boxes = candidates(im)
            off = frame.estimate(im)
            for key, net in models.items():
                for k, _, d in classify(im, boxes, off, net, centers):
                    limits[key][k] = np.maximum(limits[key][k], abs(d))
        return cls(frame, centers, minimum, movement, padding, models, limits)

    @torch.no_grad()
    def options(self, im):
        boxes = candidates(im)
        off = self.frame.estimate(im)
        results = {}
        for key, net in self.models.items():
            obs = classify(im, boxes, off, net, self.centers)
            for mode, pad in self.padding.items():
                m = project(
                    obs,
                    self.centers,
                    self.limits[key] + self.movement,
                    self.minimum,
                    pad,
                    off,
                    im.shape[:2],
                )
                if m.any():
                    results[key, mode] = m
        return results

    def refine(self, im, prior, seed):
        key = str(seed)
        if not prior.any() or not separated(
            self.centers, self.limits[key] + self.movement
        ):
            return prior
        return self.options(im).get((key, "95"), prior)

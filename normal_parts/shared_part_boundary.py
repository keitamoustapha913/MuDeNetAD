"""Refine a whole-part warning by learning to undo shifts of its edges."""

import cv2 as cv
import numpy as np
import torch
from torch import nn

from .shared_field_regions import resize
from .shared_part_rows import outline, rectify, samples
from .shared_texture_body import bodies


def edges(im, center, basis, size, k):
    """Sample each edge from the inside out in the original image."""
    offsets = np.arange(-2 * k, 2 * k + 1) * 0.5
    lines = []
    for j in range(2):
        along = np.linspace(-0.4, 0.4, 48) * size[1 - j]
        for sign in (-1, 1):
            points = (
                center
                + (size[j] / 2 + offsets[:, None, None]) * sign * basis[:, j]
                + along[None, :, None] * basis[:, 1 - j]
            )
            patch = (
                cv.remap(
                    im, (points * 2 + 0.5).astype("f"), None, cv.INTER_LINEAR
                ).astype("f")
                / 255
            )
            gray = patch.mean(2)
            grad = np.linalg.norm(np.gradient(patch, axis=0), axis=-1)
            lines.append(
                np.stack(
                    [gray.mean(1), gray.std(1), grad.mean(1), grad.std(1)], axis=-1
                )
            )
    return np.stack(lines)


def perturb(lines, k):
    x, y = [], []
    for shift in range(-k, k + 1):
        x.append(lines[:, k + shift : 3 * k + 1 + shift].reshape(len(lines), -1))
        y.extend([-shift / 2] * len(lines))
    return np.vstack(x), np.array(y, dtype="f")


@torch.random.fork_rng(devices=[])
def fit(lines, k, seed, shuffle=False):
    torch.manual_seed(seed)
    x, y = map(torch.from_numpy, perturb(lines, k))
    mean = x.mean(0)
    scale = x.std(0).clamp_min(0.01)
    x = (x - mean) / scale
    net = nn.Sequential(nn.Linear(x.size(1), 64), nn.SiLU(), nn.Linear(64, 1))
    if shuffle:
        y = y[torch.randperm(len(y))]
    opt = torch.optim.AdamW(net.parameters(), lr=0.004)
    for _ in range(400):
        idx = torch.randint(len(y), (256,))
        loss = nn.functional.smooth_l1_loss(net(x[idx]).flatten(), y[idx])
        opt.zero_grad()
        loss.backward()
        opt.step()

    @torch.no_grad()
    def predict(x):
        return (
            net((torch.from_numpy(x) - mean) / scale)
            .flatten()
            .numpy()
            .clip(-k / 2, k / 2)
        )

    return predict


def draw(shape, center, basis, size, offsets):
    left, right, top, bottom = np.repeat(size / 2, 2) + offsets
    corners = np.array([[-left, -top], [right, -top], [right, bottom], [-left, bottom]])
    vertices = (corners @ basis.T + center) * 2 + 0.5
    out = np.zeros(shape, "B")
    cv.fillConvexPoly(out, np.rint(vertices).astype("i"), 1)
    return out > 0


class Boundary:
    def __init__(self, images, n, body, seed):
        self.body = body
        self.k = k = body.base.k
        self.axis = body.base.axes[:, 0]
        self.methods = {}
        self.details = []
        data = [[], []]
        for i, im in enumerate(images):
            labels, ids, *_ = bodies(body.predict(im), k)
            if len(ids) != 2:
                continue
            for index in ids:
                box = rectify(labels == index, self.axis)
                data[int(i >= n)].append(edges(im, *box, k))
        if not all(data):
            return
        train, valid = map(np.vstack, data)
        x, y = perturb(valid, k)
        self.methods = {
            "boundary_box": lambda x: np.zeros(len(x)),
            "boundary_gradient": lambda x: (
                (x.reshape(len(x), -1, 4)[:, :, 2].argmax(1) - k) / 2
            ),
            "boundary_shuffled": fit(train, k, seed, True),
            "boundary_learned": fit(train, k, seed),
        }
        for name, predict in self.methods.items():
            error = abs(predict(x) - y).mean()
            self.details.append(
                f"{name} edges {len(train)} {len(valid)} shift_mae {error:.4f}"
            )

    def locate(self, im, x, prior):
        outputs = dict.fromkeys(self.methods, prior)
        if not prior.any() or not self.methods:
            return outputs
        mask, _ = self.body.locate(im, x, 2)
        if mask is None or not np.array_equal(
            np.repeat(np.repeat(mask, 2, axis=0), 2, axis=1), prior
        ):
            return outputs
        box = rectify(mask, self.axis)
        k = self.k
        lines = edges(im, *box, k)
        features = lines[:, k : 3 * k + 1].reshape(4, -1)
        for name, predict in self.methods.items():
            outputs[name] = draw(prior.shape, *box, predict(features))
        return outputs


def split(profile):
    """Choose one change point minimizing within-region squared error."""
    a = np.asarray(profile, dtype="f").reshape(len(profile), -1)

    def cost(x):
        return ((x - x.mean(0)) ** 2).sum()

    return min(range(1, len(a)), key=lambda i: cost(a[:i]) + cost(a[i:])) / len(a)


def appearance(im, box, side):
    _, center, basis, size = box
    y, x = np.mgrid[-0.45:0.45:60j, -0.5:0.5:32j]
    points = (np.stack([-x if side else x, y], -1) * size) @ basis.T + center
    return cv.remap(im, (points * 2 + 0.5).astype("f"), None, cv.INTER_LINEAR).mean(0)


def centroid(g):
    """Position of color within each aligned row, in profile bins."""
    weight = g.sum(-1)
    return np.divide(
        g @ np.arange(g.shape[-1]),
        weight,
        out=np.full(weight.shape, np.inf),
        where=weight > 0,
    )


def pitch_outline(shape, regions, values, step, start):
    """Use one learned repeat interval, centered on the array of sites."""
    side, row = np.unravel_index(values.argmax(), values.shape)
    _, center, basis, size = regions[side]
    mid = (row - (values.shape[1] - 1) / 2) * step
    along = start * size[0] / 2 * (-1 if side else 1)
    origin = center + basis @ [along, mid]
    return draw(
        shape, origin, basis, np.array([(1 - start) * size[0], step]), np.zeros(4)
    )


class Study:
    archive = "shared_link_profile_results.txt"
    baseline = "separate_neural"

    def __init__(self, images, xs, n, inventory, sections, seed):
        self.methods = ()
        self.details = []
        if not sections.limits or not inventory.methods:
            return
        self.sections = sections
        self.boundary = Boundary(images, n, sections.body, seed)
        if not self.boundary.methods:
            return
        self.details.extend(self.boundary.details)
        profiles = [
            appearance(im, box, side)
            for im, x in zip(images[:n], xs[:n], strict=True)
            for side, box in enumerate(sections.extract(im, x))
        ]
        if not profiles:
            return
        typical = np.median(profiles, axis=0)
        self.starts = {
            "boundary_brightness": split(typical.mean(1)),
            "boundary_color": split(typical),
        }
        self.details.append(f"starts {self.starts} prior {sections.material}")
        limits = []
        for im, x in zip(images, xs, strict=True):
            group = samples(sections.extract(im, x), sections.step, sections.border)
            if group is not None:
                limits.append(centroid(group).min())
        if not limits:
            return
        self.minimum = min(limits)
        self.details.append(f"boundary_centroid minimum {self.minimum:.5f}")
        self.methods = (
            *self.boundary.methods,
            *self.starts,
            "boundary_both",
            "boundary_shift",
            "boundary_pitch",
        )

    def locate(self, im, x, prior):
        outputs = dict.fromkeys(self.methods)
        if not self.methods or not prior.any():
            return outputs
        boxes = self.boundary.locate(im, x, prior)
        if boxes["boundary_box"] is not prior:
            outputs.update(boxes)
            for name in ("boundary_both", "boundary_shift", "boundary_pitch"):
                outputs[name] = boxes["boundary_gradient"]
            return outputs
        s = self.sections
        regions = s.extract(im, x)
        g = samples(regions, s.step, s.border)
        if g is None:
            return outputs
        name = "average_row"
        values = s.scores(g, s.predictors[name], name)

        def draw_row(bounds):
            return outline(x.shape, regions, values, s.limits[name], bounds)

        if np.array_equal(resize(draw_row(s.material), prior.shape), prior):
            for key, lo in self.starts.items():
                outputs[key] = draw_row((lo, 1))
            outputs["boundary_both"] = outputs["boundary_brightness"]
            if centroid(g).flat[values.argmax()] < self.minimum:
                outputs["boundary_shift"] = outputs["boundary_brightness"]
                outputs["boundary_pitch"] = pitch_outline(
                    prior.shape,
                    regions,
                    values,
                    s.step,
                    self.starts["boundary_brightness"],
                )
        return outputs

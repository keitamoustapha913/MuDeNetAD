"""Find material that neither the normal backdrop nor a linked assembly explains."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
from scipy.spatial import cKDTree

from .landmark_surface import parts
from .path_surface import observe


def patches(im, w):
    gray = cv.cvtColor(im, cv.COLOR_BGR2GRAY)
    x = cv.resize(
        gray, (im.shape[1] // 2, im.shape[0] // 2), interpolation=cv.INTER_AREA
    )
    return np.lib.stride_tricks.sliding_window_view(
        np.pad(x, w // 2, mode="reflect"), (w, w)
    )[::2, ::2]


def samples(images, rows, r, w, seed):
    """Sample backdrop beyond the landmark segment and foreground near its ends."""
    rng = np.random.default_rng(seed)
    back = []
    fore = []
    step = max(1, len(images) // 48)
    for im, row in zip(images[::step], rows[::step], strict=True):
        z = patches(im, w)
        y, x = np.mgrid[: z.shape[0], : z.shape[1]]
        points = np.stack([x, y], axis=-1) * 4
        a, b = row[:2, :2]
        delta = b - a
        pos = np.clip(((points - a) @ delta) / max(1, delta @ delta), 0, 1)
        dist = np.linalg.norm(points - a - pos[..., None] * delta, axis=-1)
        border = np.minimum.reduce([x, y, z.shape[0] - 1 - y, z.shape[1] - 1 - x])
        valid = (dist > 2 * r) & (border > w // 4)
        near = (
            np.minimum(
                np.linalg.norm(points - a, axis=-1), np.linalg.norm(points - b, axis=-1)
            )
            < 0.4 * r
        )
        if not valid.any() or not near.any():
            continue
        for pool, mask in ((back, valid), (fore, near)):
            u, v = np.where(mask)
            ids = rng.choice(len(u), 200)
            pool.append(z[u[ids], v[ids]].reshape(len(ids), -1))
    if not back:
        return None
    return np.concatenate(back).astype("f"), np.concatenate(fore).astype("f")


@dataclass
class BackdropPatches:
    w: int
    mean: np.ndarray
    basis: np.ndarray
    tree: cKDTree
    limit: float

    @classmethod
    def learn(cls, train, rows, r, width, seed):
        w = max(5, 2 * round(0.6 * width) + 1)
        values = samples(train, rows, r, w, seed)
        if values is None:
            return None
        back, fore = values
        mean, basis = cv.PCACompute(back, mean=None, maxComponents=10)
        values = (back - mean) @ basis.T
        tree = cKDTree(values)
        high = np.percentile(tree.query(values, k=2)[0][:, 1], 99)
        typical = np.median(tree.query((fore - mean) @ basis.T)[0])
        if high >= typical:
            return None
        return cls(w, mean, basis, tree, float((high + typical) / 2))

    def predict(self, im):
        z = patches(im, self.w)
        v = z.reshape(-1, self.w**2).astype("f")
        dist = self.tree.query((v - self.mean) @ self.basis.T)[0].reshape(z.shape[:2])
        border = self.w // 4
        dist[:border] = dist[-border:] = 0
        dist[:, :border] = dist[:, -border:] = 0
        return cv.resize(dist, im.shape[1::-1]) > self.limit


def path_points(frame, line, gap):
    lo, hi = gap.span.bounds
    return (
        frame.origin
        + np.arange(lo, hi)[:, None] * frame.axis / 160
        + (line[:, None] - frame.half) * frame.normal
    )


def residual(im, boxes, frame, line, bg, gap):
    mask = bg.predict(im)
    exclude = np.zeros(im.shape[:2], "uint8")
    for b in boxes:
        cv.fillConvexPoly(exclude, np.rint(b).astype("i"), 1)
    path = path_points(frame, line, gap)
    cv.polylines(exclude, [np.rint(path).astype("i")], False, 1, round(gap.width))
    margin = round(gap.width * 1.5)
    valid = (
        cv.dilate(
            exclude, cv.getStructuringElement(cv.MORPH_ELLIPSE, (margin * 2 + 1,) * 2)
        )
        == 0
    )
    return np.uint8(mask & valid)


def describe(boxes, frame, line, gap):
    """Measure where the strip connects in the local frame of each foreground part."""
    order = np.argsort(np.stack([b.mean(0) for b in boxes]) @ frame.axis)
    path = path_points(frame, line, gap)
    out = []
    for i, idx in enumerate(order):
        box = boxes[idx]
        edges = np.roll(box, -1, axis=0) - box
        norms = np.linalg.norm(edges, axis=1).clip(1)
        axes = edges / norms[:, None]
        j = np.argmax(axes @ frame.normal)
        points = path if i == 0 else path[::-1]
        local = (points - box.mean(0)) @ axes[j]
        stop = max(2, len(points) // 8)
        out.extend([norms[j], np.median(local[stop // 3 : stop])])
    return np.array(out)


def largest(mask):
    count, labels, stats, _ = cv.connectedComponentsWithStats(mask)
    if count <= 1:
        return np.zeros_like(mask, bool)
    return labels == 1 + stats[1:, cv.CC_STAT_AREA].argmax()


def scene(im, row, parts_model, path_model):
    boxes = list(parts(parts_model.net, im, parts_model.radius))
    if len(boxes) != 2:
        return None
    gap = path_model.gap
    frame, line, z, *_ = observe(path_model.texture, gap, im, row)
    pos = describe(boxes, frame, line, gap)
    return boxes, frame, line, np.r_[pos, np.median(z, 0) / 4]


@dataclass
class PathBackdrop:
    prior: object
    bg: BackdropPatches | None
    tree: object = None
    limit: float = 0.0
    area: int = 0

    @classmethod
    def learn(cls, train, val, seed=42):
        from .path_scan import PathScan

        prior = PathScan.learn(train, val, seed)
        if prior.surface is None:
            return cls(prior, None)
        detector = prior.scan.detector
        rows = np.stack([np.column_stack(detector.locate(im)) for im in train])
        gap = prior.surface.gap
        model = prior.prior.surface
        bg = BackdropPatches.learn(train, rows, model.radius, gap.width, seed)
        if bg is None:
            return cls(prior, None)
        data = []
        for im, row in zip(train, rows, strict=True):
            view = scene(im, row, model, prior.surface)
            if view is not None:
                data.append(view[-1])
        if not data:
            return cls(prior, None)
        tree = cKDTree(data)
        errors = []
        areas = []
        for im in val:
            view = scene(im, np.column_stack(detector.locate(im)), model, prior.surface)
            if view is None:
                continue
            errors.append(tree.query(view[-1])[0])
            areas.append(int(largest(residual(im, *view[:3], bg, gap)).sum()))
        if not errors:
            return cls(prior, None)
        return cls(prior, bg, tree, float(max(errors)), max(areas))

    def masks(self, im):
        prior = self.prior.predict(im)
        out = {
            m: prior
            for m in (
                "prior",
                "visible",
                "compatible",
                "foreign",
                "trimmed",
                "joined",
                "retained",
                "filled",
            )
        }
        if self.bg is None or prior.all():
            return out
        scan = self.prior.scan
        row = np.column_stack(scan.detector.locate(im))
        if not self.prior.surface.supported(row):
            return out
        view = scene(im, row, self.prior.prior.surface, self.prior.surface)
        if view is None:
            return out
        gap = self.prior.surface.gap
        base = scan.base
        observation = base.span.inspect(im, row, base.scan.vacancy.threshold)
        if observation is not None and observation[0] in ("missing", "extra"):
            return out
        if prior.any():
            vacancy = base.scan.masks(
                im, {"spatial": base.limit}, offset=base.frame.estimate(im)
            )["spatial"][0]
            if np.array_equal(prior, vacancy):
                out["visible"] = np.zeros_like(prior)
            out["compatible"] = out["visible"]
            if self.tree.query(view[-1])[0] <= self.limit:
                masks = base.masks(im, row)
                if (
                    np.array_equal(prior, masks["confirmed"])
                    and not masks["prior"].any()
                ):
                    out["compatible"] = np.zeros_like(prior)
        out["joined"] = out["compatible"]
        out["retained"] = out["filled"] = out["visible"]
        mask = largest(residual(im, *view[:3], self.bg, gap))
        if mask.sum() > max(self.area, 4 * gap.width**2):
            out["foreign"] = out["retained"] = mask
            # Holes inside an unexplained object can resemble the backdrop.
            contours = cv.findContours(
                np.uint8(mask), cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE
            )[0]
            filled = cv.drawContours(np.zeros_like(mask, np.uint8), contours, -1, 1, -1)
            out["filled"] = filled > 0
            k = 2 * round(gap.width / 2) + 1
            small = (
                cv.erode(
                    np.uint8(mask), cv.getStructuringElement(cv.MORPH_ELLIPSE, (k, k))
                )
                > 0
            )
            out["trimmed"] = out["joined"] = small if small.any() else mask
        return out

    def predict(self, im):
        return self.masks(im)["filled"]

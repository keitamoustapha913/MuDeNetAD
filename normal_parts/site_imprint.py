"""Inspect orientation and missing detail on independently aligned moving parts."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np

from . import site_glyph as glyph
from .mode_tracks import detail, locate
from .site_inset import aligned, extract, put


def filters(refs):
    return [
        [np.ascontiguousarray(np.rot90(detail(r), j)) for r in refs] for j in range(4)
    ]


def matches(view, box, bank):
    return np.stack(
        [
            max((locate(view, f, box) for f in group), key=lambda p: p[2])
            for group in bank
        ]
    )


def frame(inner, train, part=None):
    part = inner.part if part is None else part
    ref = inner.ref if part is inner.part else part.ref
    w, h = part.dims
    pad = min(inner.refs.shape[1:3]) // 5
    patches = []
    for im in train:
        row = aligned(im, inner.obj)
        x, y = np.int32(extract(row, part, ref)[1][:2])
        if min(x, y) < pad:
            continue
        patch = row[2][y - pad : y + h + pad, x - pad : x + w + pad]
        if patch.shape[:2] == (h + 2 * pad, w + 2 * pad):
            patches.append(patch)
    if not patches or not pad:
        return None
    mean = np.mean(patches, axis=0, dtype="f")
    spans = []
    for axis in (1, 0):
        edge = np.linalg.norm(np.diff(mean, axis=axis), axis=2).mean(axis=1 - axis)
        spans.append(
            (edge[: 2 * pad].argmax() + 1, len(edge) - edge[::-1][: 2 * pad].argmax())
        )
    (l, r), (t, b) = spans
    mask = np.zeros(mean.shape[:2], bool)
    mask[t:b, l:r] = True
    return mask, pad


def orientation(shape, rows, shift, limits, outline):
    j = rows[:, 2].argmax()
    # A half turn preserves the frame axes. Leave the interior to the earlier model.
    if j % 2 == 0 or rows[j, 2] < limits[0] or rows[j, 2] - rows[0, 2] <= limits[1]:
        return None
    mask, pad = outline
    x, y = np.int32(rows[j, :2]) - shift - pad
    return put(shape, np.rot90(mask, j), x, y)


def expanded(ref, im):
    s, _, mat = glyph.glyph_loc(glyph.glyph_feature(im), ref.kernel, ref.xy)
    if s < ref.cutoff:
        return None
    h, w = ref.kernel.shape
    mat[:, 2] -= mat[:, :2] @ np.array([h, h])
    return cv.warpAffine(
        im, mat, (w + 2 * h, 3 * h), flags=cv.WARP_INVERSE_MAP | cv.INTER_LINEAR
    ), mat


def connected(field, seed, threshold):
    _, ids = cv.connectedComponents(np.uint8(field > threshold))
    active = np.unique(ids[seed])
    return np.isin(ids, active[active > 0])


def refine(row, means, scales, net, base):
    patch, mat = row
    delta = (patch - means) / (scales + 8)
    distance = np.linalg.norm(delta, axis=3)
    i = np.median(distance, axis=(1, 2)).argmin()
    field = cv.blur(distance[i], (5, 5))
    seed = (
        cv.warpAffine(
            net.astype("B"),
            mat,
            field.shape[::-1],
            flags=cv.WARP_INVERSE_MAP | cv.INTER_NEAREST,
        )
        > 0
    )
    local = connected(field, seed, 3)
    if not local.any():
        return net
    if delta[i][local].mean() >= 0:
        return base if base is not None else net
    wide = connected(field, seed, 2)
    return cv.warpAffine(wide.astype("B"), mat, net.shape[::-1]) > 0


@dataclass
class Imprint:
    inner: object
    bank: list
    limits: tuple
    outline: tuple
    inspector: object = None
    means: object = None
    scales: object = None
    names = ("imprint_pose", "imprint_strokes", "imprint_damage")

    @classmethod
    def learn(cls, inner, train, val, seed):
        if inner is None or not len(train) or not len(val):
            return None
        outline = frame(inner, train)
        if outline is None:
            return None
        bank = filters(inner.refs)
        scores = np.stack(
            [
                matches(aligned(im, inner.obj)[0], inner.part.box, bank)[:, 2]
                for im in val
            ]
        )
        limits = (
            scores[:, 0].min(),
            max(0.0, (scores[:, 1:].max(1) - scores[:, 0]).max()),
        )
        self = cls(inner, bank, limits, outline)
        ref = glyph.Reference.learn(train, val)
        if ref is None:
            return self
        train_ref = glyph.Reference(
            ref.kernel, ref.xy, ref.healthy[: len(train)], ref.cutoff
        )
        net = glyph.learn([train_ref.examples(seed)], seed)
        labels = np.linalg.norm(
            inner.obj.colors[:, None] - inner.obj.centers, axis=-1
        ).argmin(1)
        patches = np.stack([expanded(ref, im)[0] for im in train]).astype("f")
        groups = [patches[labels == i] for i in range(len(inner.obj.centers))]
        self.means = np.stack([group.mean(0) for group in groups])
        self.scales = np.stack([group.std(0) for group in groups])
        self.inspector = glyph.Inspector.calibrate(ref, {"raw": None, "net": net})
        return self

    def options(self, im, prior):
        keep = [prior] * len(self.names)
        if prior.any():
            view, shift, _ = aligned(im, self.inner.obj)
            rows = matches(view, self.inner.part.box, self.bank)
            turn = orientation(prior.shape, rows, shift, self.limits, self.outline)
            if turn is not None and (turn & prior).any():
                return [turn] * len(self.names)
        elif self.inspector is not None:
            opts = self.inspector.options(im)
            net = opts.get("uncappednet")
            if net is not None:
                row = expanded(self.inspector.ref, im)
                if row is not None:
                    return [
                        prior,
                        net,
                        refine(row, self.means, self.scales, net, opts.get("raw")),
                    ]
        return keep

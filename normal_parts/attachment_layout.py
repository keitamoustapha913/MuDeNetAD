"""Predict a partner's extent relative to a shared attachment."""

from dataclasses import dataclass

import numpy as np

from .compatibility import Compatibility
from .endpoint_surface import attachment_offsets
from .linked import basis, rectangle


@dataclass
class AttachmentLayout:
    counts: np.ndarray
    heights: np.ndarray
    relation: Compatibility
    agreement: float
    path = None
    completion = None
    divider = None

    @staticmethod
    def codes(counts, kinds, boxes, offsets):
        # Flatten the learned subdivisions of each appearance into one vocabulary.
        n = counts[kinds]
        index = np.floor((offsets / boxes[:, 3] + 0.5) * n).astype(int)
        if np.any((index < 0) | (index >= n)):
            return None
        return np.r_[0, counts.cumsum()][kinds] + index

    @classmethod
    def learn(cls, surface, train, validation, labels, heights, seed):
        from .landmark_pair import bins

        counts = np.array([len(p.regions) for p in surface.patterns])
        if not len(validation) or len(set(counts)) != len(counts):
            return None

        def observe(im, kind=None):
            boxes = surface.boxes(im)
            offsets = attachment_offsets(
                boxes, surface.palette[bins(im)] > 0, surface.width
            )
            if offsets is None:
                return None
            if kind is None:
                kinds = abs(boxes[:, 3, None] - surface.heights).argmin(1)
            else:
                kinds = np.repeat(kind, 2)
            codes = cls.codes(counts, kinds, boxes, offsets)
            if codes is not None:
                return im, boxes, kinds, codes, offsets
            return None

        rows = [observe(im, k) for im, k in zip(train, labels, strict=True)]
        rows = [r for r in rows if r is not None]
        if len(rows) < 0.9 * len(train):
            return None
        relation = Compatibility.learn([r[3] for r in rows], seed)
        if relation is None:
            return None
        check = [observe(im) for im in validation]
        agreement = sum(r is not None and relation.accepts(r[3]) for r in check) / len(
            check
        )
        if agreement < 0.9:
            return None
        from .attachment_path import AttachmentPath

        def examples(data):
            for r in data:
                if r is not None:
                    yield (*r[:4], surface.palette[bins(r[0])] > 0)

        layout = cls(counts, heights, relation, float(agreement))
        layout.path = AttachmentPath.learn(
            layout, examples(rows), examples(check), seed
        )
        if layout.path is not None and layout.path.window is not None:
            from .partner_completion import MaskedGeometry

            def geometry(data):
                return [
                    np.column_stack((r[1][:, 2:4], r[4])) for r in data if r is not None
                ]

            layout.completion = MaskedGeometry.learn(
                geometry(rows), geometry(check), seed
            )
            layout.divider = float(np.median([r[1][:, 0].mean() for r in rows]))
        return layout

    def changes(self, codes, kinds, targets):
        # A partner supplies a specific placement. A different material alone
        # can imply several equally small repairs, so retain their union.
        starts = np.r_[0, self.counts.cumsum()]
        indices = np.concatenate([np.arange(n) for n in self.counts])
        states = np.column_stack(
            (indices, np.repeat(self.counts, self.counts) - 1 - indices)
        )
        changes = []
        for i, kind in enumerate(kinds):
            candidates = self.relation.expected(codes, i)
            if not candidates:
                return None
            target = next(iter(candidates))
            if kinds[0] != kinds[1]:
                options = states[[target]]
            else:
                if target != codes[i] or len(targets[i]) != 1:
                    return None
                other = next(iter(targets[i]))
                options = states[starts[other] : starts[other + 1]]
            delta = options - states[codes[i]]
            cost = abs(delta).sum(1)
            best = delta[cost == cost.min()]
            changes.append(best[abs(best).argmax(0), np.arange(2)])
        return np.array(changes)

    def mark(self, mask, boxes, offsets, kinds, targets):
        if offsets is None or min(boxes[:, 3]) <= 0:
            return False
        codes = self.codes(self.counts, kinds, boxes, offsets)
        if codes is None:
            return False
        changes = self.changes(codes, kinds, targets)
        if changes is None:
            return False
        spacing = np.median(self.heights / self.counts)
        for box, kind, delta in zip(boxes, kinds, changes, strict=True):
            for sign, n in zip((-1, 1), delta, strict=True):
                if n:
                    center = (
                        box[:2]
                        + basis(box)[1] * sign * (self.heights[kind] + n * spacing) / 2
                    )
                    rectangle(mask, [*center, box[2], abs(n) * spacing, box[4]], 1)
        return True

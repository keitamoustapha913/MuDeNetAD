"""Cross-check an inferred attachment against the local appearance of its seat."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch
from torch import nn

from .attachment_path import contact
from .endpoint_surface import attachment_offsets
from .landmark_pair import bins


def patches(image, boxes, kinds, codes, layout):
    """Use only the appearance window discovered by the attachment model."""
    window = layout.path.window
    u0, v0 = window.min(0)
    u1, v1 = window.max(0)
    v, u = np.mgrid[v0:v1:16j, u0:u1:48j]
    for side, (box, kind, code) in enumerate(zip(boxes, kinds, codes, strict=True)):
        count = layout.counts[kind]
        index = code - layout.counts[:kind].sum()
        for j in range(count):
            args = box, side, count, layout.heights[kind], j
            grid = contact(*args, u, v)
            patch = cv.remap(image, grid, None, cv.INTER_LINEAR)
            yield patch, bool(j == index), contact(*args, *window.T)


def observations(image, surface, layout):
    boxes = surface.boxes(image)
    offsets = attachment_offsets(boxes, surface.palette[bins(image)] > 0, surface.width)
    if offsets is None or min(boxes[:, 3]) <= 0:
        return []
    kinds = abs(boxes[:, 3, None] - surface.heights).argmin(1)
    codes = layout.codes(layout.counts, kinds, boxes, offsets)
    if codes is None or not layout.relation.accepts(codes):
        return []
    return list(patches(image, boxes, kinds, codes, layout))


def inputs(rows):
    return (
        torch.tensor(np.stack([r[0] for r in rows])).permute(0, 3, 1, 2).float() / 127.5
        - 1
    )


@dataclass
class ContactOccupancy:
    net: nn.Module
    validation: dict
    track: object = None

    @classmethod
    def learn(cls, pair, train, validation, seed, *, track=False):
        layout = pair.layout
        if layout is None or layout.path is None or layout.path.window is None:
            return None

        samples = []

        def collect(images, capture=False):
            rows = []
            for im in images:
                local = observations(im, pair.endpoints, layout)
                rows.extend(local)
                if capture:
                    from .contact_track import frame

                    membership = np.uint8(pair.endpoints.palette[bins(im)] > 0)
                    for _, expected, polygon in local:
                        if expected:
                            grid = frame(layout.path.window, polygon)
                            samples.append(
                                cv.remap(membership, grid, None, cv.INTER_NEAREST)
                            )
            return rows

        rows, check = collect(train, track), collect(validation)
        if any(
            min(sum(r[1] for r in group), sum(not r[1] for r in group)) < 8
            for group in (rows, check)
        ):
            return None
        x = inputs(rows)
        y = torch.tensor([r[1] for r in rows]).float()
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            net = nn.Sequential(
                nn.Conv2d(3, 12, 3, 2),
                nn.BatchNorm2d(12),
                nn.SiLU(),
                nn.Conv2d(12, 24, 3, 2),
                nn.BatchNorm2d(24),
                nn.SiLU(),
                nn.Flatten(),
                nn.Linear(24 * 3 * 11, 1),
            )
            opt = torch.optim.AdamW(net.parameters(), lr=0.004)
            for _ in range(400):
                i = torch.randint(len(y), (64,))
                loss = nn.functional.binary_cross_entropy_with_logits(
                    net(x[i]).flatten(), y[i]
                )
                opt.zero_grad()
                loss.backward()
                opt.step()
            net.eval()
        with torch.no_grad():
            scores = net(inputs(check)).flatten().numpy()
        expected = np.array([r[1] for r in check])
        occupied = float((scores[expected] > 0).mean())
        empty = float((scores[~expected] < 0).mean())
        if min(occupied, empty) < 0.9:
            return None
        model = cls(
            net,
            {
                "occupied": occupied,
                "empty": empty,
                "examples": len(rows),
                "checked": len(check),
            },
        )

        if track:
            from .contact_track import ContactTrack

            model.track = ContactTrack.learn(layout.path.window, samples)
            if model.track is not None:
                model.validation["track_width"] = model.track.thickness
        return model

    @torch.no_grad()
    def predict(self, pair, image):
        rows = [r for r in observations(image, pair.endpoints, pair.layout) if r[1]]
        if not rows:
            return None
        scores = self.net(inputs(rows)).flatten().numpy()
        mask = self.localize(rows, scores, image.shape[:2])
        if mask is not None and self.track is not None:
            for (_, _, polygon), score in zip(rows, scores, strict=True):
                if score < -np.log(9):
                    mask |= self.track.predict(image, pair.endpoints.palette, polygon)
        return mask

    @staticmethod
    def localize(rows, scores, shape):
        # A strong empty prediction must contradict the expected attachment.
        mask = np.zeros(shape, "uint8")
        for (_, expected, polygon), score in zip(rows, scores, strict=True):
            if expected and score < -np.log(9):
                cv.fillConvexPoly(mask, np.rint(polygon).astype("i"), 1)
        return mask.astype(bool) if mask.any() else None

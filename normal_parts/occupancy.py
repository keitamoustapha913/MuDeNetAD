"""Learn normal cell occupancy and departures using synthetic transfers."""

import cv2 as cv
import numpy as np
import torch
from torch import nn

from .boundary import BoundaryNet
from .layout import Grid, cells, mass_features
from .repeated import LocalSupport, appearance


class Occupancy(nn.Module):
    def __init__(self, n):
        super().__init__()
        self.local = nn.Sequential(
            nn.Linear(3, 24), nn.SiLU(), nn.Linear(24, 16), nn.SiLU()
        )
        self.classify = nn.Sequential(nn.Linear(32, 32), nn.SiLU(), nn.Linear(32, 3))
        self.register_buffer("scale", torch.ones(n, 3))

    def forward(self, x):
        z = self.local(x / self.scale)
        context = (z.sum(1, keepdim=True) - z) / (z.shape[1] - 1)
        return self.classify(torch.cat([z, context], 2))

    @classmethod
    def learn(cls, observations, seed, *, joint=False):
        torch.manual_seed(seed)
        x = torch.tensor(observations)
        count, n, _ = x.shape
        net = cls(n)
        net.scale.copy_(x.median(0).values.clamp_min(1))
        optimizer = torch.optim.AdamW(net.parameters(), lr=0.012)
        for _ in range(250):
            z = x[torch.randint(count, (48,))].clone()
            labels = torch.randint(3, (len(z), n))
            labels[torch.rand_like(labels, dtype=torch.float32) < 0.5] = 0
            if joint:
                # All slots in a single image can change together.
                labels[: len(z) // 2] = torch.randint(3, (len(z) // 2, 1))
            # Transfer an independently sampled object into a cell, or remove it.
            extra = x[torch.randint(count, (len(z),))]
            mask = labels == 2
            z[mask] += extra[mask]
            z[:, :, 1][mask] = torch.maximum(
                (z - extra)[:, :, 1][mask], extra[:, :, 1][mask]
            )
            z[labels == 1] *= torch.rand_like(z[labels == 1]) * 0.15
            z *= 1 + 0.04 * torch.randn_like(z)
            loss = nn.functional.cross_entropy(net(z).transpose(1, 2), labels)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        return net.eval()


class RepeatedLayout:
    support = None
    follow_support = False

    def learn_absence(self, train, validation, seed):
        """Replace the absent-cell rule only when independent slots are stable."""
        from .area_landmarks import learn_landmarks
        from .landmark_inventory import LandmarkInventory
        from .landmark_support import LandmarkSupport

        if self.vertical:
            train = np.rot90(train, axes=(1, 2)).copy()
            validation = np.rot90(validation, axes=(1, 2)).copy()
        model = learn_landmarks(train, seed, refine=True)
        if model is not None:
            inventory = LandmarkInventory.learn(model, validation)
            if inventory is not None:
                self.support = LandmarkSupport.learn(inventory, train, seed)

    @classmethod
    def learn(cls, normal, anchor, axes, seed):
        self = cls()
        self.anchor = anchor
        self.boxes = cells(axes)
        # Keep the more densely divided axis horizontal so that the same
        # cell ordering and local sampling frame survive a quarter turn.
        self.vertical = len(axes[1]) > len(axes[0])
        if self.vertical:
            rotated = axes[1], normal.shape[2] - 1 - axes[0][::-1]
            axes = Grid(rotated, axes.projection) if isinstance(axes, Grid) else rotated
            normal = np.rot90(normal, axes=(1, 2)).copy()
        self.axes = axes
        samples = np.stack([mass_features(im, anchor, axes)[2] for im in normal])
        self.typical = float(np.median(samples[:, :, 0]))
        self.boundaries = BoundaryNet.learn(normal, axes, seed)
        self.net = Occupancy.learn(samples, seed)
        self.local = LocalSupport.learn(normal, anchor, axes, seed)
        return self

    @torch.no_grad()
    def calibrate(self, validation):
        if self.vertical:
            validation = np.rot90(validation, axes=(1, 2)).copy()
        x = np.stack(
            [mass_features(im, self.anchor, self.axes)[2] for im in validation]
        )
        scores = self.net(torch.tensor(x)).softmax(-1).numpy()
        if self.boundaries is not None:
            self.boundaries.calibrate(validation, self.axes)
        self.local.calibrate(
            [
                appearance(im, *mass_features(im, self.anchor, self.axes)[:2])
                for im in validation
            ]
        )
        self.limit = np.maximum(0.5, scores.max((0, 1)) + 0.02)

    @torch.no_grad()
    def predict(self, image, relations=True):
        if self.vertical:
            score, events = self._predict(
                cv.rotate(image, cv.ROTATE_90_COUNTERCLOCKWISE), relations
            )
            return cv.rotate(score, cv.ROTATE_90_CLOCKWISE), events
        return self._predict(image, relations)

    def _predict(self, image, relations):
        mask, boxes, x = mass_features(image, self.anchor, self.axes)
        scores = self.net(torch.tensor(x[None])).softmax(-1)[0].numpy()
        result = np.zeros(mask.shape, "f")
        events = []
        if relations and self.support is not None:
            # Use the same residual fraction as synthetic removals in Occupancy.
            # A substantial remnant still needs the local damage check.
            foreground, ratio = self.support.observe(image)
            absent = ratio < 0.15
            if self.follow_support:
                result[self.support.vacant(image, absent)] = 0.95
            else:
                result[np.r_[False, absent][self.support.zones]] = 0.95
            events.extend(["absent"] * int(absent.sum()))
        for (u, v, w, h), prob in zip(boxes, scores):
            zone = np.s_[v : v + h, u : u + w]
            if relations and self.support is None and prob[1] > self.limit[1]:
                result[v + 3 : v + h - 3, u + 3 : u + w - 3] = 0.95
                events.append("absent")
            elif relations and prob[2] > self.limit[2]:
                # A foreign shape may have the same color as a normal instance.
                part = mask[zone]
                contours = cv.findContours(
                    part, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_NONE
                )[0]
                for contour in contours:
                    size = cv.minAreaRect(contour)[1]
                    area = cv.contourArea(contour)
                    if area > self.typical * 0.5 and area > 0.75 * np.prod(size):
                        part = cv.fillConvexPoly(
                            np.zeros_like(part), cv.convexHull(contour), 1
                        )
                        break
                result[zone] = (
                    cv.dilate(part, cv.getStructuringElement(cv.MORPH_CROSS, (3, 3)))
                    * 0.95
                )
                events.append("surplus")
        if relations and self.support is not None and self.follow_support:
            # One large foreground response can be a foreign object. Repeated
            # surpluses in distinct slots support an inventory change.
            extra = ratio > 1.5
            if extra.sum() >= 2:
                repeated = foreground & np.r_[False, extra][self.support.zones]
                result[repeated] = 0.95
                events.append("repeated_surplus")
        if relations and self.boundaries is not None:
            missing = self.boundaries.predict(image, self.axes)
            if missing.any():
                result = np.maximum(result, missing)
                events.append("missing_boundary")
        if not events:
            return self.local.predict(image, mask, boxes)
        return result, events

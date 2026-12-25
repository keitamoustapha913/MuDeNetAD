"""Learn compartments and distinguish materials using weak spatial supervision."""

import cv2 as cv
import numpy as np
import torch
from torch import nn


def saturation(im):
    return cv.cvtColor(im, cv.COLOR_BGR2HSV)[:, :, 1]


def descriptor(im):
    gray = cv.cvtColor(im, cv.COLOR_BGR2GRAY).astype("f")
    channels = [gray / 170, saturation(im).astype("f") / 150]
    for k in (3, 7, 17, 35):
        channels.append(abs(gray - cv.blur(gray, (k, k))) / 25)
    channels.extend([c.astype("f") / 180 for c in cv.split(im)])
    layers = np.stack(channels, -1)
    return np.concatenate([cv.blur(layers, (k, k))[::4, ::4] for k in (13, 39, 71)], -1)


def coverage_level(images):
    sample = images[:: max(1, len(images) // 48)]
    sat = np.stack([saturation(im) for im in sample])
    level, _ = cv.threshold(sat[:, ::4, ::4].reshape(-1, 1), 0, 255, cv.THRESH_OTSU)
    return level, sat


def compartments(images):
    level, sat = coverage_level(images)
    prob = cv.blur((sat > level).mean(0).astype("f"), (15, 15))
    _, labels, stats, _ = cv.connectedComponentsWithStats(np.uint8(prob > 0.23))
    parts = [
        labels == i for i in range(1, len(stats)) if stats[i, 4] > 0.08 * prob.size
    ]
    return level, parts


def split(mask, mean):
    # Seek the strongest contiguous change in the typical texture.
    feature = mean[:, :, 3]
    best = 0.0
    pieces = [mask]
    for axis in (0, 1):
        grid = np.indices(mask.shape)[axis]
        n = mask.sum()
        count = np.bincount(grid[mask]).cumsum()
        total = np.bincount(grid[mask], weights=feature[mask]).cumsum()
        gap = total / np.maximum(count, 1) - (total[-1] - total) / np.maximum(
            n - count, 1
        )
        gain = abs(gap) * np.sqrt(count * (n - count)) / n
        at = gain.argmax()
        if gain[at] > max(best, 0.08):
            best = gain[at]
            pieces = [mask & (grid <= at), mask & (grid > at)]
    return pieces


class Materials:
    spatial = None
    nested = None

    @classmethod
    def learn(cls, images, seed=42, *, learn_regions=False, regions=None):
        if regions is None:
            level, parts = compartments(images)
        else:
            level, _ = coverage_level(images)
            parts = regions
        if len(parts) < 2:
            return None
        self = cls()
        self.level = level
        self.shape = images.shape[1:3]
        self.parts = [p[::4, ::4] for p in parts]
        self.boxes = [list(cv.boundingRect(np.uint8(p))) for p in parts]
        data = np.stack([descriptor(im) for im in images[:: max(1, len(images) // 70)]])
        if learn_regions:
            from .conditional_texture import ConditionalTexture
            from .discontinuity import SurfaceNet
            from .nested import NestedInventory
            from .spatial import LocalRange, SpatialNet, separate

            self.surface = SurfaceNet.learn(images, seed)
            self.conditional = ConditionalTexture.learn(images, seed)
            self.spatial = SpatialNet.learn(images, seed)
            self.local_range = LocalRange(self.spatial, images)
            field = self.spatial.appearance_field(images, self.parts[0].shape)
            self.groups = [separate(p, field) for p in self.parts]
            self.nested = [
                NestedInventory.learn(images, part, level, seed)
                if len(group) == 1
                else None
                for part, group in zip(parts, self.groups)
            ]
        else:
            mean = data.mean(0)
            self.groups = [split(p, mean) for p in self.parts]
        self.masks = [m for group in self.groups for m in group]
        self.masks.append(~np.logical_or.reduce(self.parts))
        rng = np.random.default_rng(seed)
        inputs = []
        labels = []
        for i, m in enumerate(self.masks):
            dist = cv.distanceTransform(np.uint8(m), cv.DIST_L2, 5)
            y, x = np.where(dist > min(9, dist.max() * 0.6))
            idx = rng.integers(len(y), size=20000)
            inputs.append(data[rng.integers(len(data), size=len(idx)), y[idx], x[idx]])
            labels.extend([i] * len(idx))
        torch.manual_seed(seed)
        x = torch.tensor(np.concatenate(inputs))
        y = torch.tensor(labels)
        self.net = nn.Sequential(
            nn.Linear(x.shape[1], 48),
            nn.SiLU(),
            nn.Linear(48, 32),
            nn.SiLU(),
            nn.Linear(32, len(inputs)),
        )
        opt = torch.optim.AdamW(self.net.parameters(), lr=0.007)
        for _ in range(600):
            idx = torch.randint(len(y), (512,))
            loss = nn.functional.cross_entropy(self.net(x[idx]), y[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
        self.net.eval()
        return self

    @torch.no_grad()
    def classify(self, im):
        return torch.softmax(self.net(torch.from_numpy(descriptor(im))), -1).numpy()

    def measure(self, im):
        prob = self.classify(im)
        ratios = np.stack([prob[m].mean(0) for m in self.masks[:-1]])
        return prob, ratios

    @staticmethod
    def detail(im):
        gray = cv.cvtColor(im, cv.COLOR_BGR2GRAY)
        return cv.blur(cv.absdiff(gray, cv.blur(gray, (7, 7))), (21, 21))[::4, ::4]

    def statistics(self, im):
        texture = self.detail(im)
        gray = cv.blur(cv.cvtColor(im, cv.COLOR_BGR2GRAY), (29, 29))[::4, ::4]
        sat = saturation(im)[::4, ::4]
        color = sat > self.level
        return np.array(
            [
                [
                    color[m].mean(),
                    *np.percentile(gray[m], [2, 75]),
                    (sat[m] > self.level * 1.75).mean(),
                    (gray[m] < 90).mean(),
                    (texture[m] > 12).mean(),
                ]
                for m in self.masks[:-1]
            ]
        )

    def calibrate(self, validation, *, learn_interface=False, profile_train=None, learn_displacement=False, seed=42):
        if self.spatial is not None:
            self.spatial.calibrate(validation)
            self.local_range.calibrate(validation)
            self.surface.calibrate(validation)
            self.conditional.calibrate(validation)
            for inventory in self.nested:
                if inventory is not None:
                    inventory.calibrate(validation)
        observations = [self.measure(im) for im in validation]
        self.interfaces = {}
        if learn_interface and profile_train is not None:
            raise ValueError("Choose only one material interface model")
        self.learn_displacement = learn_displacement
        self.profile_interface = profile_train is not None
        if learn_interface or self.profile_interface:
            from .interface_profile import InterfaceProfile
            from .material_interface import MaterialInterface

            start = 0
            for index, group in enumerate(self.groups):
                if len(group) == 2:
                    columns = slice(start, start + 2)
                    fields = [p[:, :, columns] for p, _ in observations]
                    if self.profile_interface:
                        stride = max(1, len(profile_train) // 70)
                        from .displacement import Displacement

                        estimator = Displacement if learn_displacement else InterfaceProfile
                        model = estimator.learn(
                            group,
                            (self.classify(im)[:, :, columns] for im in profile_train[::stride]),
                            fields,
                            seed,
                        )
                    else:
                        model = MaterialInterface.learn(group, fields)
                    if model is not None:
                        self.interfaces[index] = model
                start += len(group)
        values = np.stack([ratios for _, ratios in observations])
        if self.spatial is not None:
            areas = np.array(
                [
                    [
                        self.foreign(prob, mask, [j]).sum()
                        for j, mask in enumerate(self.masks[:-1])
                    ]
                    for prob, _ in observations
                ]
            )
            self.foreign_limit = areas.max(0) + 3 * areas.std(0)
        self.mean = values.mean(0)
        self.std = values.std(0)
        self.low = values.min(0)
        self.high = values.max(0)
        stats = np.stack([self.statistics(im) for im in validation])
        self.bottom = stats.min(0)
        self.top = stats.max(0)
        self.spread = stats.std(0)

    @staticmethod
    def foreign(prob, part, ids):
        # Exclude background and every material native to this compartment.
        other = prob[:, :, :-1].sum(-1) - prob[:, :, ids].sum(-1)
        return part & (other > 0.5)

    def predict(self, im, relations=True):
        prob, ratios = self.measure(im)
        stats = self.statistics(im)
        score = np.zeros(prob.shape[:2], "f")
        events = []
        evidence = []
        offset = 0
        for index, (group, part) in enumerate(zip(self.groups, self.parts)):
            ids = list(range(offset, offset + len(group)))
            offset += len(group)
            for j in ids:
                m = self.masks[j]
                surprise = (self.mean[j, j] - ratios[j, j]) / (self.std[j, j] + 0.01)
                score[m] = np.clip(surprise / 8, 0, 0.59)
            if not relations:
                continue
            if len(group) == 1:
                j = ids[0]
                inventory = self.nested[index] if self.nested else None
                if inventory is not None:
                    mismatch = inventory.predict(im)
                    if mismatch is not None:
                        score[mismatch[::4, ::4]] = 0.96
                        events.append("inventory_mismatch")
                        continue
                misplaced = self.foreign(prob, part, ids)
                if ratios[j, j] < 0.4:
                    score[part] = 0.96
                    events.append("replaced_region")
                elif stats[j, 0] < self.bottom[j, 0] - 0.10:
                    empty = (
                        cv.blur(
                            np.float32(saturation(im)[::4, ::4] < self.level), (7, 7)
                        )
                        > 0.55
                    )
                    score[part & empty] = 0.97
                    events.append("underfilled")
                elif (
                    stats[j, 0] > self.top[j, 0] + 0.055
                    and stats[j, 3] > self.top[j, 3] + 0.025
                ):
                    score[part] = 0.93
                    events.append("overfilled")
                elif stats[j, 4] > self.top[j, 4] + 0.08:
                    gray = cv.cvtColor(im, cv.COLOR_BGR2GRAY)[::4, ::4]
                    dark = np.uint8(part & (gray < 123))
                    if stats[j, 4] > self.top[j, 4] + 0.2:
                        distance = cv.distanceTransform(dark, cv.DIST_L2, 5)
                        _, _, _, center = cv.minMaxLoc(
                            distance
                            * cv.distanceTransform(np.uint8(part), cv.DIST_L2, 5)
                        )
                        radius = distance[center[1], center[0]]
                        cv.circle(score, center, round(radius * 1.1), 0.93, -1)
                    else:
                        score[
                            part
                            & (gray < 85)
                            & (saturation(im)[::4, ::4] < self.level * 1.35)
                        ] = 0.9
                    events.append("dark_region")
                elif (
                    self.spatial is not None and misplaced.sum() > self.foreign_limit[j]
                ):
                    score[misplaced] = 0.94
                    events.append("misplaced_material")
                elif stats[j, 5] > self.top[j, 5] + 0.005:
                    texture = self.detail(im)
                    changed = (
                        cv.dilate(np.uint8(texture > 10), np.ones((7, 7), "uint8")) > 0
                    )
                    score[part & changed] = 0.94
                    events.append("local_texture")
                continue
            absent = [j for j in ids if stats[j, 0] < self.bottom[j, 0] - 0.23]
            if absent:
                for j in absent:
                    score[self.masks[j]] = 0.96
                    events.append("missing_material")
                continue
            # For each material, compare coverage deep inside its usual region
            # with coverage around the interface to its neighbour.
            foreign = prob[:, :, :-1].sum(-1) - prob[:, :, ids].sum(-1)
            if (foreign[part] > 0.8).mean() > 0.095:
                score[part & (foreign > 0.4)] = 0.9
                events.append("foreign_material")
                continue
            direct = self.learn_displacement and index in self.interfaces
            before = len(events)
            dominant = max(
                ids,
                key=lambda i: (
                    self.mean[i, i] - np.mean([self.mean[k, i] for k in ids if k != i])
                ),
            )
            for j in ids:
                m = self.masks[j]
                other = part & ~m
                distance = cv.distanceTransform(np.uint8(~other), cv.DIST_L2, 5)
                core = m & (distance > np.max(distance[m]) * 0.55)
                probability = prob[:, :, j]
                # A mixture moves material in both directions. Local confidence
                # can remain high even when a large amount crosses the boundary.
                crossed = self.spatial is not None and any(
                    ratios[k, j] > self.high[k, j] + 3 * self.std[k, j]
                    for k in ids
                    if k != j
                )
                if (
                    j == dominant
                    and probability[part].mean() > 0.04
                    and (
                        (crossed and ratios[j, j] < self.low[j, j] - 3 * self.std[j, j])
                        or (
                            probability[core].mean() < 0.8 * self.mean[j, j]
                            and ratios[j, j] < self.mean[j, j] - 0.15
                        )
                    )
                ):
                    score[part] = 0.95
                    events.append("mixed_materials")
                    break
                if not direct and ratios[j, j] < self.mean[j, j] - 0.18:
                    change = cv.blur(probability, (9, 9)) < 0.45
                    if (
                        probability[core].mean() < self.mean[j, j] * 0.55
                        or ratios[j, j] < 0.55 * self.mean[j, j]
                    ):
                        # Recover the interface band where neither material is pure.
                        support = cv.dilate(np.uint8(m), np.ones((11, 11), "uint8")) > 0
                        score[part & support] = 0.94
                    else:
                        score[m & change] = 0.94
                    events.append("displaced_boundary")
                    continue
                if j != dominant and (
                    stats[j, 1] > self.top[j, 1]
                    or stats[j, 2] < self.bottom[j, 2] - 2.7 * self.spread[j, 2]
                ):
                    score[m] = 0.92
                    events.append("changed_mixture")
            if direct and "mixed_materials" not in events[before:]:
                result = self.interfaces[index].predict(prob[:, :, ids])
                if result is not None:
                    band, field, event = result
                    score[part] = 0
                    score[band] = 0.94 if field is None else 0.95
                    if field is not None:
                        evidence.append((part, field))
                    events[before:] = [event]
            if "displaced_boundary" in events[before:] and index in self.interfaces:
                if self.profile_interface:
                    result = self.interfaces[index].predict(prob[:, :, ids])
                    if result is not None:
                        band, field = result
                        score[part] = 0
                        score[band] = 0.95
                        evidence.append((part, field))
                        events[before:] = ["profiled_interface"]
                    continue
                band = self.interfaces[index].predict(prob[:, :, ids])
                if band is not None:
                    score[part] = 0
                    score[band] = 0.95
                    events[before:] = ["shifted_interface"]
        if not events and self.spatial is not None:
            local = self.spatial.predict(im)
            if local.any():
                return local, ["patch_mismatch"]
            damage = self.surface.predict(im)
            if damage.any():
                return damage, ["surface_damage"]
            for inventory in self.nested:
                if inventory is not None:
                    damage = inventory.damage(im)
                    if damage.any():
                        return damage, ["component_damage"]
            damage = self.local_range.predict(im)
            if damage.any():
                return damage, ["unusual_patch"]
            damage = self.conditional.predict(im)
            if damage.any():
                return damage, ["unexpected_texture"]
            for inventory in self.nested:
                if inventory is not None:
                    damage = inventory.gap_damage(im)
                    if damage.any():
                        return damage, ["unexpected_gap_color"]
        if evidence:
            from .interface_profile import resize_ranked

            return resize_ranked(score, self.shape, evidence), events
        return cv.resize(score, self.shape[::-1]), events

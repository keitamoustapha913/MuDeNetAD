"""Discover repeatable compact shapes and learn their inventory in loose assemblies."""

import cv2 as cv
import numpy as np
import torch
from scipy.cluster.vq import kmeans2

from .multiplicity import MultiplicityNet
from .radial import (
    RadialSupport,
    TypeNet,
    damaged_sector,
    inner_boundary,
    outer_contour,
    oversized,
    profiles,
    small_annulus,
    votes,
)
from .surface import Surface, surrounding_damage
from .texture import (
    SAMPLES_PER_RADIUS,
    STRIP_SIZE,
    end_contrast,
    extension_mask,
    frequencies,
    low_contrast_end,
    missing_end,
    narrow_match,
    periodic_extension,
    reflections,
    rerank,
    spectrum,
    strips,
    surface_changes,
    terminal_color,
    unaccounted,
    worn_surface,
)


def gray(image):
    return cv.cvtColor(image, cv.COLOR_BGR2GRAY)


def isolated(im, level):
    mask = cv.morphologyEx(
        np.uint8(im > level), cv.MORPH_CLOSE, np.ones((5, 5), "uint8")
    )
    for c in cv.findContours(mask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_NONE)[0]:
        (x, y), size, angle = cv.minAreaRect(c)
        w, h = sorted(size, reverse=True)
        if h < 0.035 * min(im.shape) or w > 0.5 * max(im.shape):
            continue
        if size[1] > size[0]:
            angle += 90
        yield x, y, w, h, angle, cv.contourArea(c) / (w * h)


def dominant(values):
    counts = np.bincount(np.rint(values).astype(int))
    return np.convolve(counts, [1, 2, 3, 2, 1], mode="same").argmax()


def field(ims, centers, radius):
    # The nearest persistent ridges and boundaries around the part cloud
    # estimate the enclosing area in which a missing object could have been.
    mean = np.mean(ims, axis=0, dtype="f")
    limits = []
    for axis in (0, 1):
        signal = mean.mean(axis=axis)
        delta = np.abs(
            np.gradient(cv.GaussianBlur(signal[:, None], (1, 11), 2).ravel())
        )
        lo, hi = np.percentile(centers[:, axis], [2, 98]).astype(int)
        left = np.argmax(delta[: max(1, lo - radius)])
        right = (
            len(signal)
            - 1
            - np.argmax(delta[::-1][: max(1, len(signal) - hi - radius)])
        )
        limits.append((int(left), int(right)))
    return limits


def stable_inventory(features, seed):
    """Choose the finest partition with a repeatable multiset of part types."""
    n, count, width = features.shape
    samples = features.reshape(-1, width)
    for k in range(count, 1, -1):
        _, labels = kmeans2(samples, k, minit="++", seed=seed, iter=40)
        kinds = labels.reshape(n, count)
        counts = np.eye(k, dtype=int)[kinds].sum(1)
        expected = np.rint(np.median(counts, axis=0)).astype(int)
        support = np.all(counts == expected, axis=1).mean()
        if expected.min() > 0 and support >= 0.9:
            return kinds, expected
    return np.zeros((n, count), dtype=int), np.array([count])


class Inventory:
    extent = None
    radial = None
    landmarks = None

    @classmethod
    def learn(cls, images, seed=42, *, learn_support=False):
        ims = [gray(im) for im in images[:: max(1, len(images) // 90)]]
        level = np.percentile(np.array(ims)[:, ::4, ::4], 95)
        proposals = [(i, *p) for i, im in enumerate(ims) for p in isolated(im, level)]
        compact = np.array([p for p in proposals if p[3] < 1.15 * p[4] and p[6] > 0.65])
        if len(compact) < len(ims) * 0.3:
            return None
        radius = round(dominant(compact[:, 3]) / 2)
        compact = compact[abs(compact[:, 3] - 2 * radius) < radius * 0.15]
        if len(compact) < len(ims) * 0.3:
            return None
        self = cls()
        self.r = radius
        self.limits = field(ims, compact[:, 1:3], radius)
        m = round(1.2 * radius)
        y, x = np.mgrid[-m : m + 1, -m : m + 1]
        d = np.hypot(y, x)
        self.rings = [
            np.where((d >= k) & (d < k + 1)) for k in range(round(0.35 * radius), m)
        ]
        self.level = level
        crops = np.stack(
            [cv.getRectSubPix(ims[int(i)], d.shape, (x, y)) for i, x, y, *_ in compact]
        )
        mean = np.median(crops, axis=0)
        profile = np.array([mean[idx].mean() for idx in self.rings])
        if profile.max() - profile[0] < 35:
            return None
        self.templates = elongated(ims, level, radius)
        if not self.templates:
            return None
        self.background = np.median(ims, axis=0).astype("uint8")
        self.area = np.zeros_like(self.background)
        for axis, (left, right) in enumerate(self.limits):
            signal = self.background.mean(axis=axis)
            grad = np.abs(
                np.gradient(cv.GaussianBlur(signal[:, None], (1, 11), 2).ravel())
            )
            hi = int(np.percentile(compact[:, axis + 1], 98)) + radius
            if hi < len(signal):
                right = hi + np.argmax(grad[hi:])
            self.limits[axis] = (int(left), int(right))
        (x, x2), (y, y2) = self.limits
        self.area[y:y2, x:x2] = 1
        self.interior = cv.erode(self.area, np.ones((radius, radius), "uint8"))
        self.boxes = [[x, y, x2 - x, y2 - y]]
        candidates = np.stack([votes(gray(im), radius, self.area) for im in images])
        scores = candidates[:, :, 0]
        if learn_support:
            multiplicity = MultiplicityNet.learn(scores, seed)
            if multiplicity is None:
                return None
            self.count = multiplicity.count
        else:
            self.count = int(np.argmax(np.mean(scores[:, :-1] - scores[:, 1:], 0)) + 1)
        self.floor = float(np.percentile(scores[:, self.count], 99) * 1.15)
        if self.floor > np.percentile(scores[:, self.count - 1], 1):
            return None
        data = [
            profiles(im, p[: self.count], radius) for im, p in zip(images, candidates)
        ]
        features = np.stack([row[0] for row in data])
        aux = np.concatenate([row[1] for row in data])
        self.damage_limit = np.maximum(aux.max(0) * 1.05, 1e-4)
        if learn_support:
            from .nested import CountNet

            grouping = CountNet.discover(features, seed)
            if grouping is None:
                kinds = np.zeros(features.shape[:2], dtype=int)
                self.expected = np.array([self.count])
            else:
                kinds, _ = grouping.identify(features)
                self.expected = grouping.expected.astype(int)
        else:
            kinds, self.expected = stable_inventory(features[:, :, :20], seed)
        self.surface = Surface(images)
        samples = []
        for im in ims[::3]:
            matches = line_candidates(im, self.templates, radius, self.limits)
            if matches[0, 0] > 0:
                samples.append(spectrum(strips(im, matches[:1], radius)))
        self.periods = frequencies(np.concatenate(samples)) if samples else []
        self.net = TypeNet.learn(features, kinds, self.expected, seed)
        if learn_support:
            self.radial = RadialSupport(self.net, features, self.r)
        return self

    @torch.no_grad()
    def measure(self, image):
        im = gray(image)
        remaining = im.copy()
        peaks = votes(im, self.r, self.area)
        disks = peaks[peaks[:, 0] >= self.floor]
        if len(disks):
            features, aux = profiles(image, disks, self.r)
            confidence = self.net(torch.from_numpy(features)).softmax(-1).numpy()
            damage = (aux / self.damage_limit).max(1)
        else:
            confidence = np.empty((0, len(self.expected)))
            damage = np.empty(0)
        for _, x, y in disks:
            cv.circle(remaining, (int(x), int(y)), round(1.13 * self.r), 0, -1)
        lines = line_candidates(remaining, self.templates, self.r, self.limits)
        texture = cv.subtract(im, cv.blur(im, (self.r | 1, self.r | 1)))
        bright = np.uint8(
            (remaining > self.level) & (texture > 32) & (self.interior > 0)
        )
        residual = []
        for line in lines:
            p, q = np.rint(line[2:] + self.r / 9).astype(int).reshape(2, 2)
            cv.line(bright, p, q, 0, round(self.r * 1.6))
            cv.circle(
                bright, (p * 0.88 + q * 0.12).astype(int), round(self.r * 1.25), 0, -1
            )
            residual.append(int(bright.sum()))
        return confidence, disks, lines, residual, damage

    def refine(self, im, disks, limit=2):
        clean = im.copy()
        for _, x, y in disks:
            cv.circle(clean, (int(x), int(y)), round(self.r * 1.13), 0, -1)
        candidates = line_candidates(
            clean, self.templates, self.r, self.limits, all_poses=True
        )
        return rerank(clean, candidates, self.r, self.periods, limit)

    def learn_extents(self, normal, seed):
        from .extent import ExtentNet, recurring_count

        if len(self.templates) != 2:
            return
        lengths = [
            (t.shape[1] - 2 * self.r) * SAMPLES_PER_RADIUS / self.r
            for t in self.templates
        ]
        if max(lengths) > STRIP_SIZE or np.ptp(lengths) < 10:
            return
        rows = []
        for image in normal:
            im = gray(image)
            peaks = votes(im, self.r, self.area)
            disks = peaks[peaks[:, 0] >= self.floor]
            lines = np.asarray(self.refine(im, disks, limit=None))
            rows.append((lines, strips(im, lines, self.r)) if len(lines) else None)
        count = recurring_count(rows, self.periods, seed)
        if count < len(lengths):
            return
        selected = [
            (pair[0][:count], pair[1][:count])
            if pair is not None and len(pair[0]) >= count
            else None
            for pair in rows
        ]
        self.extent = ExtentNet.fit(selected, lengths, seed)
        if self.extent is not None:
            from .landmarks import LandmarkNet
            from .pose import PoseNet

            landmarks = LandmarkNet.learn(normal, seed)
            if landmarks is not None and landmarks.count == count:
                self.landmarks = landmarks

            self.extent.pose = PoseNet.fit(
                map(gray, normal), selected, self.extent.expected, lengths, self.r, seed
            )

    def calibrate(self, validation):
        measurements = [self.measure(image) for image in validation]
        contrast = []
        changes = []
        fades = []
        extensions = []
        reflections_seen = []
        extent_samples = []
        endpoints = []
        extras = []
        count = int(self.extent.expected.sum()) if self.extent is not None else 2
        for image, row in zip(validation, measurements):
            im = gray(image)
            proposals = self.refine(
                im, row[1], limit=count + int(self.extent is not None)
            )
            matches = proposals[:count]
            if self.landmarks is not None:
                starts = np.asarray([line[2:4] for line in matches]) + self.r / 10
                endpoints.append((image, starts))
            if self.extent is not None and len(proposals) > len(matches):
                extended = np.asarray(proposals)
                extras.append((extended, strips(im, extended, self.r)))
            if self.extent is not None and len(matches) == count:
                pair = np.asarray(matches)
                extent_samples.append((pair, strips(im, pair, self.r)))
            reflections_seen.append(reflections(im, row[1], self.r, self.interior)[0])
            extensions.extend(d for d, *_ in periodic_extension(im, matches, self.r))
            fades.extend(f for f, *_ in terminal_color(image, matches, self.r))
            changes.extend(d for d, _, _ in surface_changes(image, matches, self.r))
            contrast.extend(value for value, _ in end_contrast(im, matches, self.r))
        if self.extent is not None:
            if len(extent_samples) >= 0.9 * len(validation):
                self.extent.calibrate(extent_samples, extras)
            else:
                self.extent = None
        if self.landmarks is not None and not self.landmarks.bind(endpoints, self.r):
            self.landmarks = None
        self.reflection_limit = min(reflections_seen) * 0.95
        self.extension_limit = max(extensions, default=1) * 1.5
        self.fade_limit = max(fades, default=1) * 1.5
        self.change_limit = max(changes, default=1) * 1.1
        self.end_limit = min(contrast, default=0) * 0.9
        left = np.array([row[3] for row in measurements])
        # Use the learned inventory for both absence and identity checks.
        # The older transfer path has no extent predictor.
        if self.extent is not None and 2 <= count <= left.shape[1]:
            self.n_lines = count
        else:
            self.n_lines = 2 + int(np.argmax(-np.diff(np.median(left, 0))))
        self.min_energy = float(left[:, self.n_lines - 2].min() * 0.73)
        shapes = [oversized(gray(im), self.r, self.area) for im in validation]
        holes = [
            inner_boundary(gray(im), row[1], self.r, self.interior)[0]
            for im, row in zip(validation, measurements)
        ]
        self.small_limit = 1.4 * max(
            small_annulus(gray(im), row[1], self.r, self.interior)[0]
            for im, row in zip(validation, measurements)
        )
        self.hole_limit = max(holes) * 1.22
        self.shape_limit = max(p[4] * p[5] for p in shapes) * 1.4

    def remaining_extent(self, im, disks, lines):
        texture = cv.subtract(im, cv.blur(im, (self.r | 1, self.r | 1)))
        energy = np.uint8((im > self.level) & (texture > 32))
        for _, x, y in disks:
            cv.circle(energy, (int(x), int(y)), round(self.r * 1.13), 0, -1)
        for line in lines:
            p, q = np.rint(line[2:] + self.r / 9).astype(int).reshape(2, 2)
            cv.line(energy, p, q, 0, round(self.r * 1.6))
            cv.circle(
                energy, (p * 0.88 + q * 0.12).astype(int), round(self.r * 1.25), 0, -1
            )
        mask = cv.blur(energy.astype("f"), (9, 9)) > 0.04
        stats = cv.connectedComponentsWithStats(mask.astype("uint8"))[2][1:]
        (l, r), (t, b) = self.limits
        return max(
            [0]
            + [
                np.hypot(w, h)
                for x, y, w, h, _ in stats
                if x > l - 6 and x + w < r - 6 and y > t - 9 and y + h < b + 7
            ]
        )

    def predict(self, image, relations=True):
        confidence, disks, lines, residual, damage = self.measure(image)
        score = np.zeros_like(self.area, dtype="f")
        events = []
        kinds = confidence.argmax(1)
        counts = np.bincount(kinds, minlength=len(self.expected))
        uncertain = (confidence.max(1) < 0.97).any() or (damage > 1).any()
        shortage = len(disks) < self.count or (
            (counts < self.expected).any() and not uncertain
        )
        lost = residual[self.n_lines - 2] < self.min_energy
        im = gray(image)
        if lost:
            length = self.remaining_extent(im, disks, lines[: self.n_lines - 1])
            shortest = min(t.shape[1] - 2 * self.r for t in self.templates)
            lost = length < shortest * 0.75
        if relations and (shortage or lost):
            score[self.area > 0] = 0.95
            # A missing part may occupy free space within the assembly.
            # Exclude already observed parts from this uncertainty region.
            for _, x, y in disks:
                cv.circle(score, (int(x), int(y)), self.r, 0, -1)
            for line in lines[: self.n_lines - int(lost)]:
                p, q = np.rint(line[2:] + self.r / 9).astype(int).reshape(2, 2)
                cv.line(score, p, q, 0, self.r)
            events.append("missing_instance")
            return score, events
        _, u, v, r, outer, inner, hole = oversized(gray(image), self.r, self.area)
        if outer * inner > self.shape_limit:
            score[outer_contour(im, (u, v), round(r), int(hole))] = 0.99
            return score, ["unusual_scale"]
        unusual = self.surface.unexpected_color(image)
        if unusual.any():
            # For a stain concentrated on a known rim, limit the blurred
            # colour response to the physical support of that component.
            y, x = np.where(unusual)
            for _, u, v in disks:
                distance = np.hypot(x - u, y - v)
                supported = (distance >= 0.55 * self.r) & (distance <= 1.09 * self.r)
                if supported.mean() > 0.6:
                    unusual[y[~supported], x[~supported]] = False
                    break
            else:
                if unusual.sum() < self.r**2:
                    unusual = cv.dilate(np.uint8(unusual), np.ones((5, 5), "uint8")) > 0
            score[unusual] = 0.97
            return score, ["color"]
        strength, center, inside, outside = inner_boundary(
            im, disks, self.r, self.interior
        )
        if strength > self.hole_limit:
            cv.circle(score, center, outside, 0.98, -1)
            cv.circle(score, center, inside, 0, -1)
            return score, ["novel_aperture"]
        intrusion = self.surface.intrusion(im)
        if intrusion.any():
            score[
                surrounding_damage(
                    im, intrusion, self.area, disks, lines[: self.n_lines], self.r
                )
            ] = 0.95
            return score, ["intrusion"]
        if relations and self.extent is not None:
            count = int(self.extent.expected.sum())
            proposals = self.refine(im, disks, limit=count + 1)
            if self.extent.surplus(im, proposals, self.r, self.templates, score):
                return score, ["surplus_length"]
            refined = proposals[:count]
        else:
            refined = self.refine(im, disks)
        contrast, center = small_annulus(im, disks, self.r, self.interior)
        if contrast > self.small_limit:
            cv.circle(score, center, round(0.73 * self.r), 0.94, -1)
            cv.circle(score, center, round(0.31 * self.r), 0, -1)
            return score, ["small_annulus"]
        ridge = narrow_match(im, refined, self.r)
        if ridge is not None:
            score[ridge] = 0.96
            return score, ["narrow_match"]
        region = unaccounted(im, disks, refined, self.r, self.area)
        if region is not None:
            # A missed alignment may join a normal part to a foreign object.
            # When a strong color outlier is present, isolate its vicinity.
            b, _, red = cv.split(cv.blur(image.astype("f"), (7, 7)))
            color = red - b
            if color[region].max() > self.surface.warm_limit:
                y, x = np.where(region & (color > self.surface.warm_limit * 0.7))
                near = cv.circle(
                    np.zeros_like(im),
                    (round(x.mean()), round(y.mean())),
                    round(1.14 * self.r),
                    1,
                    -1,
                )
                region &= near > 0
            score[region] = 0.96
            return score, ["unexplained_texture"]
        extended = extension_mask(im, refined, self.r, self.extension_limit)
        if extended is not None:
            score[extended] = 0.94
            return score, ["periodic_extension"]
        worn = worn_surface(image, refined, self.r, self.change_limit)
        if worn is not None:
            score[worn] = 0.94
            return score, ["surface_change"]
        end = low_contrast_end(im, refined, self.r, self.end_limit)
        if end is not None:
            # An intact landmark can look faint in a misaligned template.
            # Resolve the conflict only if the independent length model
            # also finds a violation of the learned inventory.
            if (
                relations
                and self.extent is not None
                and self.landmarks is not None
                and self.landmarks.present(image, end, self.r)
                and self.extent.localize(
                    im, self.landmarks.orient(image, refined, self.r), self.r, score
                )
            ):
                return score, ["landmark_extent_mismatch"]
            cv.circle(score, end, self.r, 0.93, -1)
            return score, ["atypical_end"]
        absent = missing_end(
            im, disks, self.r, self.interior, [*refined, *lines], self.reflection_limit
        )
        if absent is not None and len(disks) == self.count:
            cv.circle(score, absent, self.r, 0.9, -1)
            return score, ["missing_end"]
        for _, x, y in disks:
            sector = damaged_sector(im, int(x), int(y), self.r)
            if sector.any():
                score[sector] = 0.94
                return score, ["flat_sector"]
        for _, x, y in disks[: self.count]:
            center = (int(x), int(y))
            width = round(0.7 * self.r)
            core = cv.getRectSubPix(im, (width, width), center)
            if core.std() > 30 and core.mean() > 95:
                cv.circle(score, center, round(self.r * 0.54), 0.94, -1)
                return score, ["filled_center"]
        if (
            relations
            and self.radial is not None
            and not uncertain
            and len(disks) > self.count
            and self.radial.excess(image, disks, self.r, kinds, self.expected, score)
        ):
            return score, ["surplus_compact"]
        for fade, q, u, v in terminal_color(image, refined, self.r):
            if fade > self.fade_limit:
                box = np.array(
                    [
                        q + self.r * (a * u + b * v)
                        for a, b in [(0, -0.45), (0, 0.45), (-2.6, 0.45), (-2.6, -0.45)]
                    ]
                )
                cv.fillConvexPoly(score, np.rint(box).astype(int), 0.93)
                return score, ["terminal_color"]
        if relations and len(disks) > self.count:
            # Once the normal inventory is accounted for, an unknown extra
            # object need not resemble any known type to warrant an alarm.
            if self.radial is not None:
                present = np.bincount(kinds[: self.count], minlength=len(self.expected))
                unusual = np.array_equal(
                    present, self.expected
                ) and self.radial.unfamiliar(image, disks[self.count], self.r)
            else:
                unusual = (
                    not uncertain
                    and disks[self.count, 0] < 0.75 * disks[self.count - 1, 0]
                )
            if unusual:
                _, u, v = disks[self.count]
                center = (int(u), int(v))
                width = round(0.7 * self.r)
                core = cv.getRectSubPix(im, (width, width), center)
                if core.std() > 30:
                    cv.circle(score, center, round(self.r * 1.1), 0.92, -1)
                else:
                    cv.circle(score, center, self.r, 0.92, -1)
                    cv.circle(score, center, round(0.54 * self.r), 0, -1)
                return score, ["unusual_instance"]
        for (_, x, y), k, error in zip(disks, kinds, damage):
            point = (int(x), int(y))
            if relations and counts[k] > self.expected[k] and not uncertain:
                cv.circle(score, point, self.r, 0.88, -1)
                cv.circle(score, point, round(self.r * 0.60), 0, -1)
                events.append("excess_instance")
            else:
                cv.circle(score, point, self.r, min(0.6, float(error * 0.6)), -1)
        if (
            relations
            and not events
            and self.extent is not None
            and self.extent.localize(im, refined, self.r, score)
        ):
            events.append("extent_mismatch")
        return score, events


def elongated(ims, level, r):
    # Find repeated lengths independently of orientation.
    samples = [
        (i, x, y, w, h, ang)
        for i, im in enumerate(ims)
        for x, y, w, h, ang, _ in isolated(im, level)
        if w > 3 * r and 0.8 * r < h < 2.1 * r
    ]
    if not samples:
        return []
    lengths = np.array([p[3] for p in samples])
    result = []
    while len(lengths):
        length = int(dominant(lengths))
        if (abs(lengths - length) < 0.25 * r).sum() < len(ims) * 0.12:
            break
        crops = []
        for i, x, y, w, h, ang in samples:
            if abs(w - length) > r * 0.22:
                continue
            mat = cv.getRotationMatrix2D((x, y), ang, 1)
            mat[:, 2] += [length / 2 + r - x, 1.5 * r - y]
            crop = cv.warpAffine(ims[i], mat, (length + 2 * r, 3 * r))
            if crop[:, r : r * 2].mean() < crop[:, -2 * r : -r].mean():
                crop = crop[:, ::-1]
            crops.append(crop)
        template = np.uint8(np.median(crops, axis=0))
        if np.percentile(template[r : 2 * r, r:-r].mean(0), 10) > level * 0.76:
            result.append(template)
        lengths = lengths[abs(lengths - length) > r * 0.65]
    return result


def line_candidates(im, templates, r, limits, all_poses=False):
    factor = 4 / r
    im = np.clip(im.astype("f") - 100, 0, 85).astype("uint8")
    (l, right), (t, b) = limits
    image = cv.resize(im, None, fx=factor, fy=factor, interpolation=cv.INTER_AREA)
    h, w = image.shape
    side = int(np.hypot(w, h)) + 20
    small = [
        cv.resize(
            np.clip(tmp.astype("f") - 100, 0, 85).astype("uint8"),
            None,
            fx=factor,
            fy=factor,
            interpolation=cv.INTER_AREA,
        )
        for tmp in templates
    ]
    a = []
    for angle in range(0, 360, 6):
        mat = cv.getRotationMatrix2D((w / 2, h / 2), angle, 1)
        mat[:, 2] += [(side - w) / 2, (side - h) / 2]
        rot = cv.warpAffine(image, mat, (side, side))
        inv = cv.invertAffineTransform(mat)
        for k, tmp in enumerate(small):
            corr = cv.matchTemplate(rot, tmp, cv.TM_CCOEFF_NORMED)
            for _ in range(3):
                _, v, _, (x, y) = cv.minMaxLoc(corr)
                if v < 0.4:
                    break
                cv.circle(corr, (x, y), 6, 0, -1)
                if rot[y + 5 : y + 7, x + 5 : x + tmp.shape[1] - 5].mean() < (
                    16 if all_poses else 30
                ):
                    continue
                start, end = (
                    inv
                    @ np.array([[x + 4, x + tmp.shape[1] - 4], [y + 6, y + 6], [1, 1]])
                ) / factor
                if (
                    min(start) < l - r
                    or max(start) > right - (1 if all_poses else 2) * r
                    or min(end) < t - r
                    or max(end) > b + r
                ):
                    continue
                a.append((v, k, *np.array([start, end]).T.ravel()))
    if all_poses:
        return a
    result = []
    for p in sorted(a, reverse=True):
        line = np.array(p[2:]).reshape(2, 2)
        if any(
            np.min(
                np.linalg.norm(
                    np.linspace(*line, 10)[:, None]
                    - np.linspace(*np.array(q[-1][2:]).reshape(2, 2), 10)[None, :],
                    axis=-1,
                ),
                axis=1,
            ).mean()
            < r
            or np.linalg.norm(line[0] - q[1]) < 1.3 * r
            for q in result
        ):
            continue
        result.append((line.mean(0), line[0], p))
        if len(result) == 4:
            break
    return np.array([q[-1] for q in result] + [(0,) * 6] * (4 - len(result)))

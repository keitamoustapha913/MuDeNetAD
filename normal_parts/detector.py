"""Normal-only discovery, registration and contextual anomaly localization."""

import cv2 as cv
import numpy as np

from .atlas import Atlas, detail, locate, pad_mask, patch, salient
from .context import ContextNet
from .data import pose, register, translate
from .discovery import appearance_modes, discover, regions, track
from .relative import RelativeMotion, rotated_frame
from .residual import PixelNet


def box_mask(shape, center, half):
    y, x = np.ogrid[: shape[0], : shape[1]]
    return (abs(x - center[0]) < half[0]) & (abs(y - center[1]) < half[1])


def displaced(atlas, point):
    return np.any(abs(atlas.anchor - point) > atlas.displacement * 1.5 + 3)


def divided_evidence(distances):
    """Check whether different parts of the scene favor different variants."""
    votes = np.bincount(distances.argmin(0), minlength=len(distances))
    return votes.max() * 2 <= votes.sum()


class UnstableForeground(ValueError):
    """No consistent reference pixels remained after component discovery."""


def vote_share(distances):
    """Fraction of stable pixels backing the most popular variant."""
    return np.bincount(distances.argmin(0)).max() / distances.shape[1]


def variant_bounds(observations):
    """Weakest consensus and strongest competing relative score on healthy views."""
    shares, ratios = [], []
    for distances, evidence in observations:
        shares.append(vote_share(distances))
        second, first = np.sort(evidence)[-2:]
        ratios.append(second / first if first > 0 else 1.0)
    return min(shares), max(ratios)


def foreground_regions(boxes, template):
    """Keep motion groups supported by the mean registered product silhouette."""
    return [
        (x, y, w, h)
        for x, y, w, h in boxes
        if template[y : y + h, x : x + w].mean() > 0.5
    ]


class Detector:
    resolve_variant = False
    variant_limits = None

    @classmethod
    def fit(cls, normal, seed=42, *, foreground=False):
        aligned, template, _ = register(normal)
        labels = appearance_modes(aligned, seed)
        flow = track(aligned, labels)
        masks, encoder = discover(flow, seed)
        boxes = regions(masks, flow)
        if foreground:
            boxes = foreground_regions(boxes, template)
        features = np.stack([detail(im) for im in aligned])
        candidates = [Atlas(features, labels, box) for box in boxes]
        del features
        model = cls.from_regions(aligned, labels, template, candidates, seed)
        model.masks = masks
        model.encoder = encoder
        return model

    @classmethod
    def from_regions(cls, aligned, labels, template, candidates, seed):
        model = cls()
        model.template = template
        model.atlases = [
            a for a in candidates if np.all(a.displacement < np.array(a.box[2:]) * 0.5)
        ]
        model.avg = np.stack(
            [aligned[labels == k].mean(0, dtype="f") for k in np.unique(labels)]
        )
        model.scale = np.stack(
            [aligned[labels == k].std(0, dtype="f") for k in np.unique(labels)]
        )
        variation = model.avg.std(0).mean(2)
        model.support = salient(variation)
        stable = model.support.copy()
        for a in model.atlases:
            stable &= ~box_mask(stable.shape, a.anchor, np.array(a.box[2:]) // 2)
            a.extent = np.maximum(
                a.half,
                np.rint(np.array(a.box[2:]) / 2 - a.displacement * 0.65).astype(int),
            )
            # A template close to the camera boundary may have a larger
            # motion envelope than the available pixels.
            a.extent = np.minimum(
                a.extent,
                np.minimum(
                    a.poses.min(0), np.array(template.shape[::-1]) - a.poses.max(0)
                ),
            )
            samples = np.array(
                [patch(im, p, a.extent) for im, p in zip(aligned, a.poses)]
            )
            a.avg = np.stack(
                [samples[labels == k].mean(0, dtype="f") for k in np.unique(labels)]
            )
            a.std = np.stack(
                [samples[labels == k].std(0, dtype="f") for k in np.unique(labels)]
            )
            a.support = salient(a.avg.std(0).mean(2))
            a.fit_range(samples, labels)
        if not stable.any():
            stable = template > 0.5
        valid = template > 0.25
        for a in model.atlases:
            valid &= ~box_mask(valid.shape, a.anchor, np.array(a.box[2:]) // 2)
        if not valid.any() or not stable.any():
            raise UnstableForeground(
                "No stable foreground could be estimated from the normal views"
            )
        model.pixel = PixelNet.fit(aligned, labels, model.avg, model.scale, valid, seed)
        model.stable = stable
        model.palette = np.stack([np.median(im[stable], axis=0) for im in model.avg])
        model.bandwidth = (
            np.linalg.norm(model.palette - model.palette.mean(0), axis=1).mean() + 1
        )
        codes = np.stack(
            [
                np.stack([model.global_code(im), *[a.conf[i] for a in model.atlases]])
                for i, im in enumerate(aligned)
            ]
        )
        model.context = ContextNet.fit(codes, seed) if len(model.atlases) else None
        model.relative = {}
        for i, atlas in enumerate(model.atlases, 1):
            if model.context.selected[i].any():
                motion = RelativeMotion.learn(aligned, atlas, labels, seed)
                if motion is not None:
                    model.relative[i] = motion
        return model

    def calibrate(self, validation, *, variant_limits=False):
        """Estimate location-dependent uncertainty using independent clean views."""
        maps = []
        registered = []
        for image in validation:
            im = translate(image, pose(image, self.template))
            registered.append(im)
            mode = self.global_code(im).argmax()
            maps.append(self.pixel.score(im, self.avg[mode], self.scale[mode]))
        self.variant_limits = None
        if variant_limits and len(self.avg) > 1:
            self.variant_limits = variant_bounds(
                self.variant_evidence(im) for im in registered
            )
        for i, motion in self.relative.items():
            motion.calibrate(registered, self.atlases[i - 1])
        maps = np.stack(maps)
        self.calibration = np.maximum(
            maps.mean(0) + 3 * maps.std(0), cv.blur(maps.max(0), (15, 15))
        )

    def variant_evidence(self, image):
        distances = np.abs(self.avg - image).mean(-1)[:, self.stable]
        return distances, np.exp(-distances / 15).mean(1)

    def global_code(self, image):
        color = np.median(image[self.stable], axis=0)
        return np.exp(-np.linalg.norm(self.palette - color, axis=1) / self.bandwidth)

    def encode(self, image):
        f = detail(image)
        matches = [a.match(f) for a in self.atlases]
        return np.stack([self.global_code(image), *[s for s, p in matches]]), [
            p for s, p in matches
        ]

    def predict(self, image, relations=True, *, link_check=None):
        if image.shape[:2] != self.template.shape:
            raise ValueError("Image shape differs from the training views")
        if not hasattr(self, "calibration"):
            raise ValueError(
                "Calibrate the model on normal validation images before predicting"
            )
        shift = pose(image, self.template)
        im = translate(image, shift)
        codes, positions = self.encode(im)
        if relations:
            for i, motion in self.relative.items():
                atlas = self.atlases[i - 1]
                point = positions[i - 1]
                whole_candidate = codes[i].max() >= atlas.floor * 0.7 and displaced(
                    atlas, point
                )
                mask = motion.predict(
                    im, point, codes[i].argmax(), whole_candidate=whole_candidate
                )
                if mask is not None:
                    return translate(np.float32(mask), -np.array(shift)), [
                        f"relative_shift_{i}"
                    ]
        # Reconstruct the global code from distributed evidence so an
        # anomalous subregion cannot erase the state of the entire object.
        distances, evidence = self.variant_evidence(im)
        mode = evidence.argmax()
        if (
            relations
            and self.resolve_variant
            and self.context is not None
            and self.context.selected[0].any()
        ):
            # When a partial color change splits the pixel votes, use the
            # prediction from the other components to break a close tie.
            expected = self.context.expected_variant(codes)
            if self.variant_limits is None:
                ambiguous = (
                    divided_evidence(distances)
                    and evidence[expected] >= 0.9 * evidence.max()
                )
            else:
                share, ratio = self.variant_limits
                ambiguous = (
                    vote_share(distances) < share
                    and evidence[expected] > ratio * evidence.max()
                )
            if ambiguous:
                mode = expected
        codes[0] = np.exp(
            -np.linalg.norm(self.palette - self.palette[mode], axis=1) / self.bandwidth
        )
        errors = (
            self.context.deviations(codes[None])[0]
            if self.context is not None
            else np.zeros(len(codes))
        )
        conflicts = errors > 1 if link_check is None else link_check(codes, errors > 1)
        response, context = self._surface(im, mode)
        events = []
        linked = []
        for i, (a, p) in enumerate(zip(self.atlases, positions), 1):
            expected = box_mask(response.shape, a.anchor, np.array(a.box[2:]) // 2)
            confidence = codes[i].max()
            actual = box_mask(response.shape, p, a.extent)
            if confidence < a.floor * 0.7:
                events.append(f"{self._unmatched(a, im, response, expected)}_{i}")
                continue
            context[actual] = False
            if displaced(a, p):
                response[expected | actual] = 10
                events.append(f"moved_{i}")
                continue
            x, y = p
            w, h = a.extent
            if x < w or y < h or x + w > im.shape[1] or y + h > im.shape[0]:
                continue
            local = patch(im, p, a.extent)
            k = codes[i].argmax() if self.context.selected[i].any() else mode
            local_score = self._local_score(a, local, k)
            patch(response, p, a.extent)[:] = local_score
            if relations and conflicts[i] and confidence >= a.floor * 0.9:
                linked.append((i, p, a))
        # Is the entire layer novel, or is a coherent subset consistent?
        normal_fraction = (distances.min(0) < 15).mean()
        novel = evidence.max() < 0.28 and (
            normal_fraction < 0.3 or evidence.max() < 0.2
        )
        if not events:
            # Close gaps between strong responses while excluding components.
            support = (response > 3.75).astype("uint8")
            spread = cv.morphologyEx(
                support,
                cv.MORPH_CLOSE,
                cv.getStructuringElement(cv.MORPH_ELLIPSE, (15, 15)),
            )
            broad = cv.blur(spread.astype("f"), (31, 31)) > 0.5
            surrounding = pad_mask(broad, 5) & context
            response[surrounding] = np.maximum(response[surrounding], 4)
        if not events and not linked and not novel:
            self._propagate(im, response, context, positions, mode)
        if not events and (linked or novel):
            response[context] = 10
            if not novel:
                for i, p, a in linked:
                    patch(response, p, a.extent)[a.support] = 10
                    events.append(f"conflict_{i}")
            else:
                events.append("novel_global")
        return translate(np.clip(response / 6, 0, 1), -np.array(shift)), events

    def _surface(self, im, mode):
        """Suppress unsupported alarms before evaluating the moving parts."""
        values = np.abs(im - self.avg[mode]) / (self.scale[mode] + 5)
        raw = cv.blur(values.mean(2), (7, 7))
        base = self.pixel.score(im, self.avg[mode], self.scale[mode])
        response = base * 6
        response[self.template < 0.25] = 0
        # Require a seed with a large standardized residual for every
        # predicted region. Restore moderate evidence around these seeds.
        high = self.calibration
        confident = (base > 0.9) & (raw > 3.5) & (high < 0.75) & (self.template > 0.25)
        calibrated = (base > 0.625) & (self.template > 0.25)
        n, components, stats, _ = cv.connectedComponentsWithStats(
            calibrated.astype("uint8")
        )
        count = np.bincount(components[confident], minlength=n)
        accept = (count > 40) & (count > 0.03 * stats[:, cv.CC_STAT_AREA])
        accept[0] = False
        response *= np.where(accept[components], 1, 0.42)
        response *= np.clip(raw / 1.6, 0.4, 1)
        response = cv.morphologyEx(response, cv.MORPH_CLOSE, np.ones((9, 9), "uint8"))
        for part in self.atlases:
            unreliable = box_mask(
                raw.shape, part.anchor, part.extent + part.displacement + 8
            )
            response[unreliable] = np.minimum(raw[unreliable] * 0.25, 2)
        context = pad_mask(self.support, round(0.08 * min(im.shape[:2]))) & (
            self.template > 0.5
        )
        if self.support.any():
            hull = cv.convexHull(cv.findNonZero(self.support.astype("uint8")))
            extent = cv.fillConvexPoly(np.zeros_like(raw), hull, 1)
            context &= pad_mask(extent, round(0.015 * min(im.shape[:2])))
        context &= self.template > 0.65

        return response, context

    @staticmethod
    def _unmatched(a, im, response, expected):
        """Distinguish rotations, unfamiliar patterns and absent parts."""
        reference = a.avg.mean(0)
        region = getattr(a, "interior", None)
        if region is None:
            region = a.support
        best = (-np.inf, None, 0)
        f = detail(im)
        for kernel in a.kernels:
            for rotation in range(45, 360, 45):
                kh, kw = kernel.shape
                transform = cv.getRotationMatrix2D((kw / 2, kh / 2), rotation, 1)
                alt = cv.warpAffine(kernel, transform, (kw, kh))
                value, point = locate(f, alt, a.anchor, int(a.displacement.max() * 2))
                best = max(best, (value, point, rotation))
        if best[0] > a.floor * 0.9:
            _, q, angle = best
            frame = getattr(a, "footprint", None)
            if frame is not None and angle != 180:
                response[rotated_frame(frame, q, angle, expected)] = 10
                return "rotated"
            target = box_mask(response.shape, q, a.extent)
            transform = cv.getRotationMatrix2D(tuple(map(float, q)), angle, 1)
            turned = cv.warpAffine(
                target.astype("uint8"), transform, response.shape[::-1]
            )
            union = target | (turned > 0)
            # Invariant borders provide no evidence for a larger
            # region beyond the internal pattern.
            if (
                angle == 180
                and region.any()
                and patch(response, q, a.extent).shape == region.shape
            ):
                n, l, stats, _ = cv.connectedComponentsWithStats(region.astype("uint8"))
                local = l == (1 + stats[1:, cv.CC_STAT_AREA].argmax())
                patch(response, q, a.extent)[pad_mask(local, 3)] = 10
            else:
                response[union] = 10
            return "rotated"
        kernel = detail(reference.astype("uint8"))
        kernel[region] = 0
        _, q = locate(detail(im), kernel, a.anchor, int(a.displacement.max() * 1.5))
        sample = patch(im, q, a.extent)
        if sample.shape == reference.shape and np.median(abs(sample - reference)) < 25:
            patch(response, q, a.extent)[:] = 0
            n, l, stats, _ = cv.connectedComponentsWithStats(region.astype("uint8"))
            if n > 1:
                mask = l == (1 + stats[1:, cv.CC_STAT_AREA].argmax())
                mask = cv.morphologyEx(
                    mask.astype("uint8"),
                    cv.MORPH_CLOSE,
                    np.ones((9, 9), "uint8"),
                )
                patch(response, q, a.extent)[pad_mask(mask, 2)] = 10
            return "unknown"
        else:
            response[expected] = 10
            return "absent"

    @staticmethod
    def _local_score(a, local, k):
        """Compare appearance in the frame attached to the observed part."""
        anomaly = (np.abs(local - a.avg[k]) / (a.std[k] + 8)).mean(2)
        lo, hi = a.limits[k]
        gap = cv.blur(np.maximum(np.maximum(lo - local, local - hi), 0).mean(2), (5, 5))
        local_score = cv.morphologyEx(gap, cv.MORPH_CLOSE, np.ones((7, 7), "uint8")) * (
            3.75 / a.limit
        )
        # Extend confident defects into neighbouring pixels whose
        # contrast exceeds the usual envelope but falls below the peak.
        core = local_score > 3.75
        filled = pad_mask(core, 4) & (local_score > 1.3)
        local_score[filled] = np.maximum(local_score[filled], 4)
        local_score = np.maximum(local_score, np.minimum(cv.blur(anomaly, (5, 5)), 3))
        # Compare expected and actual local high-frequency occupancy.
        f = detail(local)
        ideal = detail(a.avg[k])
        gap = np.maximum(
            cv.blur(ideal, (3, 3))
            - cv.dilate(cv.blur(f, (3, 3)), np.ones((5, 5), "uint8")),
            0,
        )
        missing = cv.dilate(cv.blur(gap, (5, 5)), np.ones((5, 5), "uint8"))
        inside = box_mask(local_score.shape, a.extent, a.half)
        local_score[inside] = np.maximum(local_score[inside], missing[inside] / 5)
        return local_score

    def _propagate(self, im, response, context, positions, mode):
        # Infer anomalous portions occluded by an independently moving
        # region from their local appearance in the nearest visible band.
        high_response = response > 3.75
        for a, p in zip(self.atlases, positions):
            actual = box_mask(response.shape, p, a.extent)
            ring = pad_mask(actual, round(min(a.extent) * 0.80)) & ~actual
            adjacent = ring & context
            if high_response[adjacent].sum() > 0.06 * adjacent.sum():
                # Propagate the measured colour shift around an occlusion.
                delta = self.avg[mode] - im
                shift_vector = np.median(delta[adjacent & high_response], axis=0)
                direction = shift_vector / (np.linalg.norm(shift_vector) + 1e-6)
                projection = cv.blur((delta * direction).sum(2), (11, 11))
                potential = (projection > 24) & adjacent
                bridges = cv.morphologyEx(
                    (potential | high_response).astype("uint8"),
                    cv.MORPH_CLOSE,
                    np.ones((13, 13), "uint8"),
                )
                _, links = cv.connectedComponents(bridges)
                propagated = (
                    np.isin(links, np.unique(links[high_response]))
                    & adjacent
                    & (links > 0)
                )
                response[propagated] = np.maximum(response[propagated], 4)

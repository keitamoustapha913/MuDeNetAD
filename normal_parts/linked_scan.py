"""Combine learned vacancy, compatibility, material coverage and relative position."""

from dataclasses import dataclass

import numpy as np

from .code_pixels import CodePixels
from .context_absence import ContextAbsence, complete
from .material_span import MaterialSpan, describe
from .paired_code import PairedCode
from .position_frame import FramePolicy
from .role_scan import RoleScan
from .span_backdrop import Backdrop
from .span_break import SpanBreak
from .span_completion import Completion
from .span_links import SpanLinks
from .span_offset import Offset
from .span_profile import Profile
from .span_range import Paths
from .span_repairs import Repairs
from .span_scale import SpanScale
from .vacancy import Vacancy


@dataclass
class LinkedScan:
    scan: RoleScan
    frame: FramePolicy
    limit: float
    code: PairedCode
    pixels: CodePixels | None
    missing: ContextAbsence | None
    span: MaterialSpan | None
    scale: SpanScale | None
    continuity: SpanBreak | None
    backdrop: Backdrop | None = None
    offset: Offset | None = None
    links: SpanLinks | None = None
    repairs: Repairs | None = None
    profile: Profile | None = None
    completion: Completion | None = None
    paths: Paths | None = None

    @classmethod
    def learn(cls, train, val, rows, seed):
        vacancy = Vacancy.learn(
            train, val, rows["train"], rows["val"], float(rows["radius"]), seed
        )
        if vacancy is None:
            return None
        scan = RoleScan.fit(vacancy, train, rows["train"], seed)
        frame = FramePolicy.fit(train, val, seed, ridge=scan.frame)
        limit = min(
            float(scan.inspect(im, frame.estimate(im))[1]["spatial"].min())
            for im in val
        )
        code = PairedCode.learn(train, val, rows, seed)
        pixels = CodePixels.learn(code, train, val, rows, seed)
        missing = span = scale = None
        if pixels is not None:
            missing = ContextAbsence.learn(pixels, train, val)
            span = MaterialSpan.learn(code, missing.colors, train, val, rows, seed)
            if span is not None:
                scale = SpanScale.learn(rows["train"], rows["val"], seed)
        continuity = SpanBreak.learn(span, val, rows, seed) if span else None
        model = cls(scan, frame, limit, code, pixels, missing, span, scale, continuity)
        if span is not None:
            model.links = SpanLinks.learn(span, train, val, rows, seed)
        if model.links is not None:
            model.repairs = Repairs.learn(model.links, train, rows["train"])
            if model.repairs is not None:
                model.completion = Completion.learn(
                    model.links, model.repairs, val, rows, seed
                )
        if continuity:
            model.backdrop = Backdrop.learn(continuity, train, rows, seed, val)
            model.offset = Offset.learn(continuity, val, rows, seed)
            model.profile = Profile.learn(continuity, val, rows, seed)
            model.paths = Paths.learn(continuity, train, val, rows, seed)
        return model

    def masks(self, image, row):
        vacancy = self.scan.vacancy
        coarse, _ = self.scan.masks(
            image, {"spatial": self.limit}, offset=self.frame.estimate(image)
        )["spatial"]
        conflicts = self.code.conflicts(image, row)
        for j, point in conflicts.items():
            coarse |= vacancy.project(image.shape[:2], point, vacancy.masks[j])
        if conflicts:
            coarse |= self.pixels.masks(image, row, conflicts)["neural"]
        prior = coarse.copy()
        if self.missing is not None:
            prior |= self.missing.predict(
                image, visibility=(row[:-1, 2], vacancy.threshold)
            )
        union = local = prior
        observation = (
            self.span.inspect(image, row, vacancy.threshold) if self.span else None
        )
        if observation is not None:
            kind, extra = observation
            union = prior | extra
            if kind == "missing":
                local = coarse | extra
            elif kind != "position" or not conflicts:
                local = union
        alarm = self.scale.alarm(row) if self.scale else None
        whole = np.ones_like(prior) if alarm else None
        combined = whole if alarm else local
        repaired = exposed = flat = shifted = unrestricted = combined
        surface = np.zeros_like(combined)
        extra_profile = np.zeros_like(combined)
        if not alarm and self.continuity:
            patch = self.continuity.predict(image, row, vacancy.threshold)
            if patch is not None:
                repaired = combined | patch
            if self.backdrop is not None and complete(row[:-1, 2], vacancy.threshold):
                frame, sample = self.continuity.sample(image, row)
                if patch is not None and patch.any():
                    errors = self.backdrop.measure(image, patch, frame)
                    present, average = self.backdrop.exposed(errors)
                    if present:
                        exposed = repaired
                    else:
                        surface = patch
                    if average:
                        flat = repaired
                _, width = describe(sample, self.span.bounds)
                if self.offset and self.span.width[0] <= width <= self.span.width[1]:
                    if self.profile:
                        gap, step = self.profile.predict(sample, frame, image.shape[:2])
                        if (
                            gap is not None
                            and gap.any()
                            and self.backdrop.exposed(
                                self.backdrop.measure(image, gap, frame)
                            )[0]
                        ):
                            extra_profile |= gap
                        if step is not None:
                            extra_profile |= step
                    raw = self.offset.predict(
                        sample, frame, image.shape[:2], require_material=False
                    )
                    if raw is not None:
                        unrestricted = combined | raw
                    offset = self.offset.predict(sample, frame, image.shape[:2])
                    if offset is not None:
                        shifted = combined | offset
            else:
                exposed = flat = repaired
        routed = exposed | shifted
        location = added = fallback = routed
        repair = hybrid = confirmed = routed
        if not alarm and self.links:
            conflict = self.links.inspect(image, row, vacancy.threshold)
            if conflict is not None:
                kind, location = conflict
                repair = self.links.inspect(
                    image, row, vacancy.threshold, repairs=self.repairs
                )[1]
                hybrid = repair if kind == "identity" else repair | routed
                eligible = self.links.inspect(
                    image, row, vacancy.threshold, repairs=self.repairs, confirm=True
                )
                if eligible is not None:
                    confirmed = (
                        eligible[1]
                        if eligible[0] == "identity"
                        else eligible[1] | routed
                    )
                added = routed | location
                if not routed.any():
                    fallback = location
        profile = confirmed | extra_profile
        options = {}
        if self.completion and profile.any() and not alarm:
            options = self.completion.masks(image, row, vacancy.threshold)
        vacant = options.get("vacant", profile)
        paths = {}
        if (
            self.paths
            and not alarm
            and observation is not None
            and observation[0] == "missing"
        ):
            paths = self.paths.masks(image, row)
        return {
            **{
                name: paths.get(name, vacant)
                for name in ("straight", "unpaired", "range", "path")
            },
            "recolored": paths.get("recolored", np.zeros_like(vacant)),
            "specific": location,
            "repair": repair,
            "hybrid": hybrid,
            "confirmed": confirmed,
            "profile": profile,
            **{
                name: options.get(name, profile)
                for name in ("tip", "permuted", "partner", "vacant")
            },
            "supplement": added,
            "fallback": fallback,
            "unrestricted": exposed | unrestricted,
            "surface": surface & ~routed,
            "routed": routed,
            "flat": flat,
            "exposed": exposed,
            "shifted": shifted,
            "all": repaired | shifted,
            "continuity": repaired,
            "prior": prior,
            "union": union,
            "local": local,
            "global_union": whole if alarm else union,
            "combined": whole if alarm else local,
        }

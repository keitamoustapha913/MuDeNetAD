"""Fit normal variants, paired components and material relationships on image batches."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np

from . import (
    change_regions,
    conserved_types,
    exposed_material,
    interior_scales,
    live_shading,
    material_breaks,
    material_chroma,
    material_origin,
    material_outline_choice,
    material_regions,
    material_residual,
    material_shade,
    pair_spacing,
    paired_instances,
    paired_links,
    path_palette,
    pose_exchange,
    pose_relabel,
    pose_shorter,
    pose_shortfall,
    pose_support,
    pose_surplus,
    repeat_detail,
    repeated_subparts,
    surface_coherence,
    surface_core,
    surface_depth,
    surface_film,
    surface_glint,
    texture_spread,
    variant_detail,
    variant_extent,
    variant_positions,
)
from .area_landmarks import thumbnail
from .attachment import Attachment
from .length_continuity import prepare_sample
from .live_context import Context
from .live_damage import fit_damage
from .live_grid import restore, shrink
from .live_lengths import Lengths
from .live_outline import fit_outline
from .live_radial import fit_radial
from .live_relationships import fit_materials, fit_partners
from .live_review import Review
from .live_surface import Surface
from .live_texture import fit_texture
from .mark_prediction import RepeatedError
from .material_insert import Insert
from .material_marks import Marks
from .mixture_footprint import MixtureFootprints
from .mobile_counts import gray_image
from .path_scratch import Scratch
from .span_intrusion import Intrusion


def batch(transform, images):
    return np.stack([transform(im) for im in images])


def fit_variants(train, valid, small, held, found, seed):
    _, ids, turns, layout, widths = found

    def compact(images):
        return np.ascontiguousarray(np.rot90(images, turns, (1, 2)))

    def gray(im):
        return np.ascontiguousarray(np.rot90(gray_image(im), turns))

    def color(im):
        upright = np.rot90(im, turns)
        scale = 320 / upright.shape[0]
        return cv.resize(upright, None, fx=scale, fy=scale, interpolation=cv.INTER_AREA)

    p = variant_extent.profile(compact(small), ids, layout, seed)
    q = variant_extent.identity(compact(small), ids, layout, seed)
    check = compact(held)
    levels, conflicts = variant_extent.measurements(p(check), q(check), layout)
    low, normal, high = map(int, np.percentile(levels, [0, 50, 100]))
    position_train = batch(gray, train)
    positions = variant_positions.fit(
        position_train,
        batch(gray, valid),
        ids,
        layout,
        position_train.shape[1] / max(small.shape[1:3]),
        seed,
    )
    x, y = batch(color, train), batch(color, valid)
    residual = material_residual.fit(x, y, ids, layout, widths, seed)
    detail = variant_detail.fit(x, y, ids, layout)

    def predict(im, mask):
        def project(m):
            return restore(np.rot90(m, -turns), im.shape[:2])

        if not conflicts.any():
            view = compact(thumbnail(im)[None])
            level, flag = variant_extent.measurements(p(view), q(view), layout)
            if flag[0] or not low <= level[0] <= high:
                visible = variant_extent.masks(
                    view[0], layout, widths, normal, level[0], flag[0]
                )[-1]
                if visible.any():
                    mask = project(visible)
        if positions is not None and not mask.any():
            mask = project(positions[0](gray(im))[-1])
        oriented = color(im)
        if residual is not None and (hit := residual[0](oriented)) is not None:
            local, _, candidate = hit
            bound = round(residual[2] ** 2 * mask.size / candidate.size)
            if (local and mask.sum() < bound) or (not local and not mask.any()):
                mask = project(candidate)
        if detail is not None and (hit := detail[0](oriented)) is not None:
            mask = project(hit[-1])
        return mask

    return predict


def fit_pairs(train, valid, turn, seed):
    def observation(im):
        raw = np.rot90(im, turn)
        view = cv.resize(
            raw,
            (320, round(320 * raw.shape[0] / raw.shape[1])),
            interpolation=cv.INTER_AREA,
        )
        return paired_links.measure(view, np.rot90(thumbnail(im), turn))

    def crop(im):
        return cv.resize(np.rot90(im, turn), (320, 160), interpolation=cv.INTER_AREA)

    links = paired_links.fit(
        list(map(observation, train)), list(map(observation, valid)), seed
    )
    x, y = batch(crop, train), batch(crop, valid)
    paired = paired_instances.fit_normal(x, y, seed)
    repeated = repeated_subparts.fit_normal(x, y, seed)
    spacing = pair_spacing.fit_normal(x, y)

    def predict(im, mask):
        def project(m):
            return restore(np.rot90(m, -turn), im.shape[:2])

        if links is not None and not mask.any():
            link = links[0](observation(im))
            if link is not None:
                mask = project(link[1])
        view = crop(im)
        if paired is not None:
            cut, refs, views = paired
            direct, learned = views(view[None], [paired_instances.boxes(view, cut)])[0]
            box = paired_instances.infer(direct, refs[0])[1]
            segment = paired_instances.infer(learned, refs[1])[1]
            if box.any() and segment.any():
                mask = project(segment)
        if repeated is not None:
            net, parts, params, limit = repeated
            hit = repeated_subparts.infer(net, parts(view), params, limit)
            if hit is not None:
                score, opts = hit
                mask = project(opts[int(score > 0.95)])
        if spacing is not None:
            cut, params, limit, limits = spacing
            hit = pair_spacing.localize(
                pair_spacing.observations(view, cut, params, limit), limits
            )
            if hit is not None:
                mask = project(hit[1])
        return mask

    return predict


def fit_material(train, valid, small, held, seed):
    features = batch(material_regions.features, small)
    counts = None
    if material_regions.discover(features[:24]) is not None:
        counts = conserved_types.model(small, held, seed)
    labels = material_regions.discover(features)
    spread = None
    if labels is not None and len(texture_spread.adjacent(labels)) == 1:

        def texture(im):
            return texture_spread.texture(shrink(im), labels.shape)

        spread = texture_spread.fit_normal(
            batch(texture, train), batch(texture, valid), labels, seed
        )
    if counts is None and spread is None:
        return None

    def predict(im, mask):
        if counts is not None and not mask.any():
            mask = restore(counts[0](thumbnail(im))[-1], mask.shape)
        if spread is not None:
            _, predict_texture, extent, limits, single, _, interior = spread
            probs = extent(predict_texture(texture(im)[None]))[0]
            j = int(probs[2] > probs[1])
            if probs[j + 1] > limits[j]:
                candidate = restore(interior if j else single, mask.shape)
                if not mask.any() or (j and mask.sum() < candidate.sum()):
                    mask = candidate
        return mask

    return predict


@dataclass
class Composition:
    checks: tuple

    @classmethod
    def fit(
        cls,
        train,
        valid,
        seed,
        *,
        lengths=True,
        surfaces=True,
        texture=True,
        radial=True,
        compact=True,
        outlines=True,
        context=True,
        relationships=True,
        final_review=True,
        learned_path=True,
        intrusions=True,
        attachments=True,
        path_scratches=True,
        material_inserts=True,
        material_marks=True,
        repeated_error=True,
        mark_context=True,
        mark_mining=True,
        wide_marks=True,
        mark_outlines=True,
        revisit_marks=True,
        mixture_footprints=True,
        shared_coverage=True,
        interior_confidence=True,
        aligned_marks=False,
        scratch_context=True,
        insert_context=True,
        trace_extent=True,
        span_context=True,
        glints=True,
        shade=True,
        exposure=True,
        chroma=True,
        learned_glints="contrast",
        gaps=True,
        landmarks=True,
        shading=True,
        border_refinement=True,
        edge_detail=True,
        surface_palette=True,
        material_outlines=True,
        pose_counts=True,
        exchanges=True,
        offsets=True,
        calibrated_exchange=True,
        overlays=True,
        breaks=True,
        interiors=True,
        learned_depth=True,
        surplus=True,
        support=True,
        adaptive=True,
        relabel=True,
        shorter=True,
        origin=True,
        cores=True,
        learned_cores=True,
        inventory=None,
    ):
        small, held = batch(thumbnail, train), batch(thumbnail, valid)
        checks = []
        variant = variant_extent.discover(small, seed)
        if variant is not None:
            checks.append(fit_variants(train, valid, small, held, variant, seed))
        orientation = paired_links.orientation(small)
        if orientation is not None:
            checks.append(fit_pairs(train, valid, orientation[0], seed))
        materials = fit_material(train, valid, small, held, seed)
        if materials is not None:
            checks.append(materials)
        damage = fit_damage(train, valid, seed)
        if damage is not None:
            checks.append(damage)
        if surfaces:
            checks.append(Surface.fit(train, valid, seed, variant).predict)
        if texture and (review := fit_texture(train, valid, seed)) is not None:
            checks.append(review)
        if (
            radial
            and (review := fit_radial(train, valid, seed, inventory, compact=compact))
            is not None
        ):
            checks.append(review)
        if outlines:
            checks.append(fit_outline(train, valid, seed))
        if lengths and (length_model := Lengths.fit(train, valid, seed)) is not None:
            checks.append(length_model.predict)
        if context:
            checks.append(Context.fit(train, valid, seed).predict)
        if relationships:
            for fit in (fit_partners, fit_materials):
                if (check := fit(train, valid, seed)) is not None:
                    checks.append(check)
        if final_review:
            checks.append(Review.fit(train, valid, seeds=(seed,))[seed].fill)
        if learned_path:
            span_data = path_palette.prepare(train, valid)
            path = path_palette.fit_path(span_data, seed, gaps=gaps)
            if path is not None:
                checks.append(path)
        if landmarks:
            detail = repeat_detail.fit_images(train, valid, seed)
            if detail is not None:
                checks.append(detail)
        if (
            shading
            and (check := live_shading.fit(train, valid, seed, border_refinement))
            is not None
        ):
            checks.append(check)
        if (
            edge_detail
            and (
                check := surface_coherence.fit_images(
                    train, valid, seed, refine=surface_palette
                )
            )
            is not None
        ):
            checks.append(check)
        if material_outlines:
            models = material_outline_choice.fit_images(train, valid, (seed,))
            if models is not None:
                checks.append(models[seed])
        if pose_counts or exchanges or surplus:
            data = prepare_sample(list(train[::3]), paired=False)
            poses = pose_shortfall.learn_prepared(data, valid)
            if poses is not None:
                if pose_counts and not surplus:
                    checks.append(pose_shortfall.predictor(poses, seed))
                if exchanges or surplus:
                    revision = pose_exchange.Revision.fit(
                        data,
                        poses,
                        valid=valid if offsets else None,
                        calibrate=calibrated_exchange and offsets,
                    )
                    if surplus:
                        shortage = poses[1] if pose_counts else None
                        surplus_model = pose_surplus.Surplus.fit(
                            revision, poses[2] + poses[3]
                        )
                        if support:
                            fit_support = (
                                pose_support.Support.select
                                if adaptive
                                else pose_support.Support.learn
                            )
                            surplus_model.support = fit_support(
                                revision, data, valid, poses[3]
                            )
                            if exchanges and adaptive and relabel:
                                surplus_model.relabel = pose_relabel.Relabel.fit(
                                    revision,
                                    surplus_model.support,
                                    list(data[0]) + list(valid),
                                    poses[2] + poses[3],
                                )
                                if shorter:
                                    surplus_model.shorter = pose_shorter.Shorter.fit(
                                        revision, surplus_model.support, valid, poses[3]
                                    )
                        checks.append(
                            lambda image, prior: surplus_model.predict(
                                image,
                                prior,
                                seed,
                                exchanges=exchanges,
                                shortage=shortage,
                            )
                        )
                    else:
                        checks.append(
                            lambda image, prior: revision.predict(image, prior, seed)
                        )
        if overlays and (check := surface_film.fit_images(train, valid)) is not None:
            checks.append(check)
        if breaks and (check := material_breaks.fit_images(train, valid)) is not None:
            checks.append(check)
        shared = None
        if interiors:
            fitted = interior_scales.fit_shared(train, valid, learned=learned_depth)
            if fitted is not None:
                check, shared = fitted
                if check is not None:
                    checks.append(check)
        areas = (
            change_regions.stable(train)
            if (origin or shade or chroma) and min(len(train), len(valid)) >= 5
            else []
        )
        if (
            origin
            and (check := material_origin.fit_images(train, valid, seed, areas=areas))
            is not None
        ):
            checks.append(check)
        if cores:
            if not learned_cores:
                check = surface_core.fit_images(train, valid)
            elif shared is not None:
                check = surface_depth.fit_shared(train, valid, *shared)
            elif not interiors or not learned_depth:
                check = surface_depth.fit_images(train, valid)
            else:
                check = None
            if check is not None:
                checks.append(check)
        if learned_path and intrusions:
            intrusion = Intrusion.fit(span_data, seed)
            if intrusion is not None:
                checks.append(intrusion.fill)
                if span_context:
                    wider = Intrusion.fit(span_data, seed, context=True)
                    checks.append(wider.fill)
        if glints and shared is not None:
            check = surface_glint.fit(
                train,
                valid,
                shared[0],
                seed=seed if learned_glints else None,
                contrast=learned_glints == "contrast",
            )
            if check is not None:
                checks.append(check)
        if shade:
            shading_model = material_shade.fit(train, valid, areas=areas)
            if shading_model is not None:
                checks.append(shading_model)
                if exposure and shared is not None:
                    correction = exposed_material.fit(
                        train, valid, shared[0], shading_model, seed
                    )
                    if correction is not None:
                        checks.append(correction)
        if (
            chroma
            and (check := material_chroma.fit(train, valid, areas=areas)) is not None
        ):
            checks.append(check)
        if learned_path and attachments:
            model = Attachment.fit(span_data, seed)
            if model is not None:
                if not trace_extent:
                    model.trace = None
                checks.append(model.fill)
        if learned_path and path_scratches:
            scratch = Scratch.fit(span_data, seed, learned=scratch_context)
            if scratch is not None:
                checks.append(scratch.fill)
        if material_inserts:
            insert = Insert.fit(train, valid, seed, learned=insert_context)
            if insert is not None:
                checks.append(insert.fill)
        if material_marks:
            marks = Marks.fit(
                train,
                valid,
                seed,
                aligned=aligned_marks,
                mine=mark_mining,
                wide=wide_marks,
                revisit=revisit_marks,
                refine=mark_outlines
                and wide_marks
                and mark_mining
                and not aligned_marks,
            )
            if marks is not None:
                checks.append(marks.fill)
        if mixture_footprints:
            footprints = MixtureFootprints.fit(
                train,
                valid,
                seed,
                shared_coverage=shared_coverage,
                interior_confidence=interior_confidence,
            )
            if footprints is not None:
                checks.append(footprints.predict)
        if repeated_error:
            recovery = RepeatedError.fit(train, valid, seed, context=mark_context)
            if recovery is not None:
                checks.append(recovery.fill)
        return cls(tuple(checks))

    def predict(self, image, prior):
        for check in self.checks:
            prior = check(image, prior)
        return prior

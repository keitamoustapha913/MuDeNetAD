"""Compare normal-only inventory qualification with generic regional predictions."""

import argparse
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from . import site_attachment_offsets as attachment
from . import site_bent_rim as bend_review
from . import site_cell_footprint as footprints
from . import site_cell_palette as palette
from . import site_cell_pose as poses
from . import site_chroma_outline as chroma_review
from . import site_chroma_profile as color_extent
from . import site_color_inventory as colors
from . import site_edge_depth as edge_review
from . import site_edge_tensor as tensor_review
from . import site_end_pair as end_pair_review
from . import site_end_roles as end_review
from . import site_erased_inventory as inventory
from . import site_exterior_patch as exposure
from . import site_gap_mass as gap_mass
from . import site_inventory_conflicts as conflict_review
from . import site_inventory_evidence as evidence_review
from . import site_inventory_outlines as outlines
from . import site_inventory_strips as strips
from . import site_item_corruption as corruption_review
from . import site_item_extent as extent_review
from . import site_item_layers as layer_review
from . import site_item_rings as ring_review
from . import site_item_tone as item_review
from . import site_length_context as length_review
from . import site_local_mix as mix
from . import site_local_reference as reference
from . import site_material_cut as boundary_review
from . import site_material_flow as material_flow
from . import site_material_memory as memory
from . import site_material_refine as material_refine
from . import site_moving_members as members
from . import site_opening_texture as opening_review
from . import site_outer_match as outer
from . import site_outline_agreement as agreement_review
from . import site_pair_accounting as accounting
from . import site_pair_displacement as displacement
from . import site_paired_views as views
from . import site_part_vote as part_vote
from . import site_partial_pairs as partial_review
from . import site_patch_recovery as recovery
from . import site_periodic_tint as periodic_review
from . import site_region_contents as contents
from . import site_region_flow as region_flow_review
from . import site_region_prediction as regions
from . import site_region_spread as spread_review
from . import site_registered_identity as registered
from . import site_registered_parts as tracked_parts
from . import site_repeat_gap as repeat_review
from . import site_shaft_context as shaft_review
from . import site_shaft_direction as direction_review
from . import site_short_pair as short_review
from . import site_span_flow as span_flow_review
from . import site_span_votes as span_votes
from . import site_spectrum as spectral
from . import site_support_flow as support_flow_review
from . import site_surface_flow as surface_review
from . import site_surplus_profiles as surplus
from . import site_template_radius as sizes
from . import site_texture_regions as texture
from . import site_tint_context as tint_review
from . import site_variant_envelope as envelope_review
from .site_set_completion_check import report


def regional(images, ref, boxes, n, m, seed, labels, *, refine=False, context=False):
    cells = regions.cell_features(images)
    z, pred = regions.territory_fit(cells[:n], cells[n:], labels, seed)
    diff = z - pred
    score = np.linalg.norm(diff, axis=2).reshape(len(z), 32, 32)
    base = regions.alarms(score, m).repeat(4, 1).repeat(4, 2)
    centers = boxes[:, :, :2]
    crops = members.patches(images, ref, centers)
    z, pred = members.model_regions(crops, n, seed)
    tracked = members.project_move(ref, centers[n + m :], members.warnings(z - pred, m))
    tracked |= members.missing(ref, boxes, n, m)
    z, pred = members.model_regions(members.distributions(crops)[0], n, seed)
    change = np.linalg.norm(z - pred, axis=-1)
    flags = change[m:] > change[:m].max()
    colors = members.project_move(
        ref,
        centers[n + m :],
        np.broadcast_to(flags[:, :, None, None], (*flags.shape, 8, 8)),
    )
    mask = first(first(base, tracked), colors)
    if refine:
        mask = outlines.compare(mask, diff[m:], cells[:n], labels, seed)
    if context:
        return mask, score.mean((1, 2)), cells
    return mask


def first(a, b):
    if a.shape != b.shape:
        raise ValueError("Predictions must refer to the same grid")
    return np.where(a.any((1, 2))[:, None, None], a, b)


def routes(common, qualified):
    if qualified is None:
        return (common,) * 4
    return common, qualified, first(common, qualified), first(qualified, common)


def restore(masks, shape):
    return np.stack(
        [
            cv.resize(m.astype("B"), shape[::-1], interpolation=cv.INTER_NEAREST)
            for m in masks
        ]
    ).astype(bool)


def score(predictions, truth):
    return np.stack(
        [
            np.column_stack([p.sum((1, 2)), truth.sum((1, 2)), (truth & p).sum((1, 2))])
            for p in predictions
        ],
        1,
    )


def run(
    roots,
    *,
    refine=False,
    gap=False,
    local=False,
    recover=False,
    occupancy=False,
    votes=False,
    spans=False,
    mixture=False,
    textures=False,
    attachments=False,
    pairs=False,
    identity=False,
    spectrum=False,
    ingredients=False,
    extent=False,
    footprint=False,
    envelope=False,
    surfaces=False,
    pose=False,
    materials=False,
    material_memory=False,
    registered_parts=False,
    exposure_review=False,
    outer_match=False,
    template_radius=False,
    pair_accounting=False,
    extra_material=False,
    paired_views=False,
    length_context=False,
    surplus_profiles=False,
    inventory_conflicts=False,
    end_roles=False,
    edge_depth=False,
    edge_span=False,
    refine_material=False,
    color_direction=False,
    inventory_strips=False,
    partial_pairs=False,
    shaft_context=False,
    shaft_direction=False,
    chroma_outline=False,
    tint_context=False,
    repeat_gap=False,
    bent_rim=False,
    opening_texture=False,
    periodic_tint=False,
    outline_agreement=False,
    item_tone=False,
    item_corruption=False,
    end_pair=False,
    short_pair=False,
    inventory_evidence=False,
    surface_flow=False,
    edge_tensor=False,
    region_flow=False,
    region_spread=False,
    item_layers=False,
    item_extent=False,
    adaptive_extent=False,
    span_flow=False,
    support_flow=False,
    material_boundary=False,
    item_rings=False,
):
    material_boundary = material_boundary or item_rings
    support_flow = support_flow or material_boundary
    span_flow = span_flow or support_flow
    adaptive_extent = adaptive_extent or span_flow
    item_extent = item_extent or adaptive_extent
    item_layers = item_layers or item_extent
    region_spread = region_spread or item_layers
    region_flow = region_flow or region_spread
    edge_tensor = edge_tensor or region_flow
    surface_flow = surface_flow or edge_tensor
    inventory_evidence = inventory_evidence or surface_flow
    short_pair = short_pair or inventory_evidence
    end_pair = end_pair or short_pair
    item_tone = item_tone or item_corruption or end_pair
    outline_agreement = outline_agreement or item_tone
    periodic_tint = periodic_tint or outline_agreement
    opening_texture = opening_texture or periodic_tint
    bent_rim = bent_rim or opening_texture
    repeat_gap = repeat_gap or bent_rim
    tint_context = tint_context or repeat_gap
    chroma_outline = chroma_outline or tint_context
    shaft_direction = shaft_direction or chroma_outline
    shaft_context = shaft_context or shaft_direction
    partial_pairs = partial_pairs or shaft_context
    inventory_strips = inventory_strips or partial_pairs
    color_direction = color_direction or inventory_strips
    refine_material = refine_material or color_direction
    edge_span = edge_span or refine_material
    edge_depth = edge_depth or edge_span
    end_roles = end_roles or edge_depth
    inventory_conflicts = inventory_conflicts or end_roles
    surplus_profiles = surplus_profiles or inventory_conflicts
    length_context = length_context or surplus_profiles
    paired_views = paired_views or length_context
    extra_material = extra_material or paired_views
    pair_accounting = pair_accounting or extra_material
    template_radius = template_radius or pair_accounting
    outer_match = outer_match or template_radius
    exposure_review = exposure_review or outer_match
    registered_parts = registered_parts or exposure_review
    material_memory = material_memory or registered_parts
    materials = materials or material_memory
    pose = pose or materials
    surfaces = surfaces or pose
    envelope = envelope or surfaces
    footprint = footprint or envelope
    extent = extent or footprint
    ingredients = ingredients or extent
    spectrum = spectrum or ingredients
    identity = identity or spectrum
    pairs = pairs or identity
    attachments = attachments or pairs
    textures = textures or attachments
    mixture = mixture or textures
    spans = spans or mixture
    votes = votes or spans
    occupancy = occupancy or votes
    recover = recover or occupancy
    local = local or recover
    gap = gap or local
    refine = refine or gap
    policies = gap_mass.POLICIES if gap else outlines.POLICIES
    if local:
        policies = reference.POLICIES
    if recover:
        policies = recovery.POLICIES
    if occupancy:
        policies = contents.POLICIES
    if votes:
        policies = part_vote.POLICIES
    if spans:
        policies = span_votes.POLICIES
    if mixture:
        policies = mix.POLICIES
    if textures:
        policies = texture.POLICIES
    if attachments:
        policies = attachment.POLICIES
    if pairs:
        policies = displacement.POLICIES
    if identity:
        policies = registered.POLICIES
    if spectrum:
        policies = spectral.POLICIES
    if ingredients:
        policies = colors.POLICIES
    if extent:
        policies = color_extent.POLICIES
    if footprint:
        policies = footprints.POLICIES
    if envelope:
        policies = envelope_review.POLICIES
    if surfaces:
        policies = poses.POLICIES if pose else palette.POLICIES
    if materials:
        policies = memory.POLICIES if material_memory else material_flow.POLICIES
    if registered_parts:
        policies = tracked_parts.POLICIES
    if exposure_review:
        policies = exposure.POLICIES
    if outer_match:
        policies = outer.POLICIES
    if template_radius:
        policies = sizes.POLICIES
    if pair_accounting:
        account_policies = (
            accounting.EXTRA_POLICIES if extra_material else accounting.POLICIES
        )
        policies = views.POLICIES if paired_views else account_policies
    if length_context:
        policies = length_review.POLICIES
    if surplus_profiles:
        policies = surplus.POLICIES
    if inventory_conflicts:
        policies = conflict_review.POLICIES
    if end_roles:
        policies = end_review.POLICIES
    if edge_depth:
        policies = edge_review.SPAN_POLICIES if edge_span else edge_review.POLICIES
    if refine_material:
        policies = (
            material_refine.DIRECTION_POLICIES
            if color_direction
            else material_refine.POLICIES
        )
    if inventory_strips:
        policies = strips.POLICIES
    if partial_pairs:
        policies = partial_review.POLICIES
    if shaft_context:
        policies = shaft_review.POLICIES
    if shaft_direction:
        policies = direction_review.POLICIES
    if chroma_outline:
        policies = chroma_review.POLICIES
    if tint_context:
        policies = tint_review.POLICIES
    if repeat_gap:
        policies = repeat_review.POLICIES
    if bent_rim:
        policies = bend_review.POLICIES
    if opening_texture:
        policies = opening_review.POLICIES
    if periodic_tint:
        policies = periodic_review.POLICIES
    if outline_agreement:
        policies = agreement_review.POLICIES
    if item_tone:
        policies = item_review.POLICIES
    if item_corruption:
        policies = corruption_review.POLICIES
    if end_pair:
        policies = end_pair_review.POLICIES
    if short_pair:
        policies = short_review.POLICIES
    if inventory_evidence:
        policies = evidence_review.POLICIES
    if surface_flow:
        policies = surface_review.POLICIES
    if edge_tensor:
        policies = tensor_review.POLICIES
    if region_flow:
        policies = region_flow_review.POLICIES
    if region_spread:
        policies = spread_review.POLICIES
    if item_layers:
        policies = layer_review.POLICIES
    extent_policies = extent_review.ADAPTIVE if adaptive_extent else extent_review.POLICIES
    if item_extent:
        policies = extent_policies
    if span_flow:
        policies = span_flow_review.POLICIES
    if support_flow:
        policies = support_flow_review.POLICIES
    if material_boundary:
        policies = boundary_review.POLICIES
    if item_rings:
        policies = ring_review.POLICIES
    if refine:
        print(policies, flush=True)
    totals = {42: [], 7: []}
    categories = []
    for root in roots:
        updates = {}
        evidence = {}
        contexts = {}
        extras = {}
        reviewers = {}
        qualified = (
            inventory.evaluate(
                root,
                identity=True,
                masks_only=True,
                spectral=updates if spectrum else None,
                length_evidence=evidence if pair_accounting else None,
                length_context=contexts if length_context else None,
                surplus_evidence=extras if surplus_profiles else None,
            )
            or {}
        )
        print(root.name, "inventory qualified", sorted(qualified), flush=True)
        train, val, test = members.gr.read_grids(root)
        ref, boxes = members.layout(train, val, test)
        labels = regions.partition(regions.proposals(train))
        paths = sorted(root.glob("test/*/*.png"))
        shape = members.gr.read(paths[0]).shape[:2]
        names = [p.parent.name for p in paths]
        categories.extend(names)
        candidate = mix.discover(train, labels) if mixture else None
        prepared = material_flow.prepare(root, train) if materials else None
        reference_groups = (
            memory.fit(prepared) if material_memory and prepared is not None else None
        )
        exterior = outer.Reference.learn(root) if outer_match and qualified else None
        distances = None
        for seed, rows in totals.items():
            if refine and seed in qualified:
                if recover:
                    cells = regions.cell_features(np.concatenate([train, val, test]))
                    if distances is None:
                        distances = reference.distances(
                            cells[: len(train)], cells[len(train) :]
                        )
                predictions = (qualified[seed],) * (1 if recover else len(policies))
            else:
                raw = regional(
                    np.concatenate([train, val, test]),
                    ref,
                    boxes,
                    len(train),
                    len(val),
                    seed,
                    labels,
                    refine=refine,
                    context=local,
                )
                if local:
                    raw, error, cells = raw
                    if distances is None:
                        distances = reference.distances(
                            cells[: len(train)], cells[len(train) :]
                        )
                if gap:
                    raw = gap_mass.compare(
                        raw[:, outlines.POLICIES.index("weighted")],
                        ref,
                        train,
                        val,
                        test,
                        seed,
                    )
                if local:
                    raw = reference.compare(
                        raw[:, gap_mass.POLICIES.index("missing_only")],
                        error,
                        *distances,
                        len(val),
                    )
                predictions = (
                    None if refine else routes(restore(raw, shape), qualified.get(seed))
                )
            if recover:
                if predictions is None:
                    idx = reference.POLICIES.index("prediction_4sd")
                    raw = raw[:, idx : idx + 1]
                proposals = recovery.predict(
                    cells[: len(train)],
                    cells[len(train) :],
                    len(val),
                    distances[1],
                    seed,
                )
            if occupancy:
                surface_layout = {}
                content_masks = contents.compare(
                    np.concatenate([train, val, test]),
                    labels,
                    len(train),
                    len(val),
                    seed,
                    footprint=footprint,
                    surfaces=surface_layout if surfaces else None,
                )
                if footprint:
                    footprint_masks = content_masks[:, 3:]
                    content_masks = content_masks[:, :3]
            if votes:
                vote_masks = part_vote.compare(
                    train, val, test, boxes[: len(train)], seed
                )
            if spans:
                span_masks = span_votes.compare(
                    np.concatenate([train, val, test]), ref, len(train), len(val), seed
                )
            if mixture:
                mix_masks = mix.compare(
                    candidate,
                    np.concatenate([train, val, test]),
                    len(train),
                    len(val),
                    seed,
                    include_surplus=ingredients,
                )
            if textures:
                texture_masks = texture.compare(train, val, test, seed)
            if attachments:
                attachment_masks = attachment.compare(
                    np.concatenate([train, val, test]), ref, len(train), len(val), seed
                )
            if pairs:
                pair_masks, stable, fraction = displacement.compare(
                    np.concatenate([train, val, test]), ref, len(train), len(val), seed
                )
                span_idx = span_votes.POLICIES.index("neural") - 1
                offset_idx = attachment.POLICIES.index("neural") - 1
                conflicts = (
                    span_masks[:, span_idx] | attachment_masks[:, offset_idx]
                ).any((1, 2))
            if identity:
                strong = part_vote.POLICIES.index("neural_strong") - 1
                identity_masks = registered.compare(
                    train,
                    val,
                    test,
                    boxes[: len(train)],
                    vote_masks[:, strong].any((1, 2)),
                    seed,
                    extent=extent,
                    envelope=envelope,
                )
                if extent:
                    split = len(registered.POLICIES) - 1
                    extent_masks = identity_masks[:, split:]
                    identity_masks = identity_masks[:, :split]
                    if envelope:
                        n_extent = len(color_extent.POLICIES) - 1
                        envelope_masks = extent_masks[:, n_extent:]
                        extent_masks = extent_masks[:, :n_extent]
            if ingredients:
                color_masks = colors.compare(
                    root,
                    train,
                    val,
                    test,
                    texture_masks[:, 1],
                    mix_masks[:, 1],
                    seed,
                    mix_masks[:, 2],
                    candidate is not None,
                )
            truth = np.stack(
                [
                    np.zeros(shape, bool)
                    if p.parent.name == "good"
                    else load_mask(root, p.parent.name, p, shape)
                    for p in paths
                ]
            )
            counts = (
                members.gr.compare_masks(raw, truth, shape)
                if predictions is None
                else score(predictions, truth)
            )
            if recover:
                extra = members.gr.compare_masks(
                    proposals.repeat(4, 2).repeat(4, 3), truth, shape
                )
                counts = recovery.combine(counts[:, 0], extra)
            if occupancy:
                idx = recovery.POLICIES.index("extended_agreement")
                counts = contents.combine(
                    counts[:, idx],
                    members.gr.compare_masks(content_masks, truth, shape),
                )
            if votes:
                idx = contents.POLICIES.index("full_first")
                counts = recovery.combine(
                    counts[:, idx], members.gr.compare_masks(vote_masks, truth, shape)
                )
            if spans:
                idx = part_vote.POLICIES.index("neural_strong")
                counts = span_votes.combine(
                    counts[:, idx], members.gr.compare_masks(span_masks, truth, shape)
                )
            if mixture:
                idx = span_votes.POLICIES.index("both_checks")
                counts = contents.combine(
                    counts[:, idx],
                    members.gr.compare_masks(mix_masks[:, :2], truth, shape),
                )
            if textures:
                idx = mix.POLICIES.index("healthy_mix")
                counts = contents.combine(
                    counts[:, idx],
                    members.gr.compare_masks(texture_masks, truth, shape),
                )
            if attachments:
                idx = texture.POLICIES.index("margin_first")
                counts = contents.combine(
                    counts[:, idx],
                    members.gr.compare_masks(attachment_masks, truth, shape),
                )
            if pairs:
                idx = attachment.POLICIES.index("confident")
                counts = displacement.combine(
                    counts[:, idx],
                    members.gr.compare_masks(pair_masks, truth, shape),
                    stable,
                    fraction * np.prod(shape),
                    conflicts,
                )
            if identity:
                idx = displacement.POLICIES.index("neural_review")
                counts = registered.combine(
                    counts[:, idx],
                    members.gr.compare_masks(identity_masks, truth, shape),
                )
            if spectrum:
                counts = spectral.combine(
                    counts[:, registered.POLICIES.index("guarded")],
                    updates.get(seed, {}),
                    truth,
                )
            if ingredients:
                counts = registered.combine(
                    counts[:, spectral.POLICIES.index("visible")],
                    members.gr.compare_masks(color_masks, truth, shape),
                )
            if extent:
                counts = registered.combine(
                    counts[:, colors.POLICIES.index("surplus")],
                    members.gr.compare_masks(extent_masks, truth, shape),
                )
            if footprint:
                counts = registered.combine(
                    counts[:, color_extent.POLICIES.index("supported")],
                    members.gr.compare_masks(footprint_masks, truth, shape),
                )
            if envelope:
                counts = registered.combine(
                    counts[:, footprints.POLICIES.index("expanded")],
                    members.gr.compare_masks(envelope_masks, truth, shape),
                )
            if surfaces:
                changes = (
                    palette.inspect(root, seed=seed, **surface_layout)
                    if surface_layout
                    else None
                )
                if pose and changes is not None:
                    changes = poses.inspect(
                        root,
                        changes,
                        surface_layout["boxes"],
                        surface_layout["warnings"].shape[-2:],
                        seed,
                    )
                counts = palette.combine(
                    counts[:, envelope_review.POLICIES.index("matched")],
                    changes,
                    truth,
                    policies=poses.POLICIES if pose else palette.POLICIES,
                )
            if materials:
                supported = (
                    texture_masks[:, 1] | mix_masks[:, 1] | color_masks[:, -1]
                ).any((1, 2))
                prior = counts[:, -1]
                updates_flow = (
                    material_flow.inspect(
                        prepared,
                        seed,
                        supported,
                        prior[:, 0] > 0,
                        color_masks[:, 0].any((1, 2)),
                    )
                    if prepared is not None
                    else None
                )
                counts = palette.combine(
                    prior, updates_flow, truth, policies=material_flow.POLICIES
                )
            if material_memory:
                prior = counts[:, -1]
                extra = (
                    memory.inspect(reference_groups, prior[:, 0] > 0)
                    if reference_groups is not None
                    else None
                )
                counts = palette.combine(prior, extra, truth, policies=memory.POLICIES)
            if registered_parts:
                learned = tracked_parts.prepare(root, train, boxes[: len(train)], seed)
                parts = (
                    tracked_parts.inspect(learned, paths)
                    if learned is not None
                    else None
                )
                counts = palette.combine(
                    counts[:, -1], parts, truth, policies=tracked_parts.POLICIES
                )
                del learned
            if exposure_review:
                patches = (
                    exposure.inspect(root, paths, seed) if seed in qualified else None
                )
                if opening_texture:
                    openings = {}
                    if patches is not None:
                        patches = opening_review.capture(patches, openings)
                counts = palette.combine(
                    counts[:, -1], patches, truth, policies=exposure.POLICIES
                )
            if outer_match:
                stains = {} if color_direction else None
                prior = counts[:, -1]
                proposals = (
                    exterior.inspect(paths, prior[:, 0], seed, colors=stains)
                    if exterior is not None and seed in qualified
                    else None
                )
                counts = palette.combine(
                    prior, proposals, truth, policies=outer.POLICIES
                )
            if template_radius:
                size_model = (
                    sizes.SizeReview.fit(exterior, root, seed)
                    if exterior is not None and seed in qualified
                    else None
                )
                corrections = (
                    size_model.inspect(paths) if size_model is not None else None
                )
                counts = palette.combine(
                    counts[:, -1], corrections, truth, policies=sizes.POLICIES
                )
            if pair_accounting:
                prior = counts[:, -1]
                proposals = (
                    accounting.inspect(
                        root,
                        paths,
                        exterior,
                        evidence[seed],
                        prior[:, 0],
                        seed,
                        extra=extra_material,
                        capture=reviewers if inventory_conflicts else None,
                    )
                    if exterior is not None and seed in evidence
                    else None
                )
                counts = palette.combine(
                    prior, proposals, truth, policies=account_policies
                )
                if inventory_conflicts:
                    material = conflict_review.material_areas(counts)
            if paired_views:
                proposals = views.inspect(root, paths, train, val, ref, seed)
                counts = palette.combine(
                    counts[:, -1], proposals, truth, policies=views.POLICIES
                )
            if length_context:
                prior = counts[:, -1]
                proposals = (
                    length_review.inspect(
                        root, paths, evidence[seed], contexts[seed], prior[:, 0], seed
                    )
                    if seed in contexts
                    else None
                )
                counts = palette.combine(
                    prior, proposals, truth, policies=length_review.POLICIES
                )
            if surplus_profiles:
                prior = counts[:, -1]
                proposals = (
                    surplus.inspect(
                        root, paths, evidence[seed], extras[seed], prior[:, 0], exterior
                    )
                    if seed in extras
                    else None
                )
                counts = palette.combine(
                    prior, proposals, truth, policies=surplus.POLICIES
                )
            if inventory_conflicts:
                prior = counts[:, -1]
                proposals = (
                    conflict_review.inspect(
                        reviewers[seed],
                        paths,
                        evidence[seed][1],
                        contexts[seed],
                        prior[:, 0],
                        material,
                        qualified[seed],
                    )
                    if seed in reviewers
                    else None
                )
                if refine_material:
                    expanded = {}
                    if proposals is not None:
                        proposals = material_refine.capture(proposals, expanded)
                counts = palette.combine(
                    prior, proposals, truth, policies=conflict_review.POLICIES
                )
            if end_roles:
                prior = counts[:, -1]
                proposals = (
                    end_review.inspect(
                        root, paths, reviewers[seed].sizes, prior[:, 0], seed
                    )
                    if seed in reviewers
                    else None
                )
                if shaft_direction:
                    ambiguous = {}
                    if proposals is not None:
                        proposals = direction_review.capture(proposals, ambiguous)
                counts = palette.combine(
                    prior, proposals, truth, policies=end_review.POLICIES
                )
            if edge_depth:
                prior = counts[:, -1]
                proposals = (
                    edge_review.inspect(
                        root, paths, prior[:, 0], seed, adaptive=edge_span
                    )
                    if seed in reviewers
                    else None
                )
                edge_policies = (
                    edge_review.SPAN_POLICIES if edge_span else edge_review.POLICIES
                )
                counts = palette.combine(
                    prior, proposals, truth, policies=edge_policies
                )
            if refine_material:
                outlines_cache = {} if chroma_outline else None
                prior = counts[:, -1]
                proposals = (
                    material_refine.inspect(
                        root,
                        paths,
                        prior[:, 0],
                        expanded,
                        reviewers[seed],
                        seed,
                        colors=stains,
                        outlines=outlines_cache,
                    )
                    if seed in reviewers
                    else None
                )
                material_policies = (
                    material_refine.DIRECTION_POLICIES
                    if color_direction
                    else material_refine.POLICIES
                )
                counts = palette.combine(
                    prior, proposals, truth, policies=material_policies
                )
            if inventory_strips:
                prior = counts[:, -1]
                proposals = (
                    strips.inspect(root, paths, prior[:, 0], reviewers[seed].roi, seed)
                    if seed in reviewers
                    else None
                )
                counts = palette.combine(
                    prior, proposals, truth, policies=strips.POLICIES
                )
            if partial_pairs:
                prior = counts[:, -1]
                proposals = (
                    partial_review.inspect(
                        root, paths, prior[:, 0], reviewers[seed], evidence[seed]
                    )
                    if seed in reviewers
                    else None
                )
                counts = palette.combine(
                    prior, proposals, truth, policies=partial_review.POLICIES
                )
            if shaft_context:
                prior = counts[:, -1]
                proposals = (
                    shaft_review.inspect(
                        root, paths, prior[:, 0], reviewers[seed].sizes, seed
                    )
                    if seed in reviewers
                    else None
                )
                counts = palette.combine(
                    prior, proposals, truth, policies=shaft_review.POLICIES
                )
            if shaft_direction:
                prior = counts[:, -1]
                proposals = (
                    direction_review.inspect(root, paths, prior[:, 0], ambiguous, seed)
                    if seed in reviewers
                    else None
                )
                counts = palette.combine(
                    prior, proposals, truth, policies=direction_review.POLICIES
                )
            if chroma_outline:
                prior = counts[:, -1]
                refined = {} if outline_agreement else None
                proposals = chroma_review.inspect(
                    root, paths, prior[:, 0], outlines_cache, seed, refined=refined
                )
                counts = palette.combine(
                    prior, proposals, truth, policies=chroma_review.POLICIES
                )
            if tint_context:
                proposals = (
                    tint_review.inspect(root, paths, reviewers[seed], seed)
                    if seed in reviewers
                    else None
                )
                counts = palette.combine(
                    counts[:, -1], proposals, truth, policies=tint_review.POLICIES
                )
            if repeat_gap:
                surface_reference = [] if periodic_tint else None
                prior = counts[:, -1]
                proposals = (
                    repeat_review.inspect(
                        root,
                        paths,
                        prior[:, 0],
                        reviewers[seed],
                        reference=surface_reference,
                    )
                    if seed in reviewers
                    else None
                )
                counts = palette.combine(
                    prior, proposals, truth, policies=repeat_review.POLICIES
                )
            if bent_rim:
                prior = counts[:, -1]
                proposals = (
                    bend_review.inspect(
                        root, paths, prior[:, 0], reviewers[seed], evidence[seed], seed
                    )
                    if seed in reviewers
                    else None
                )
                counts = palette.combine(
                    prior, proposals, truth, policies=bend_review.POLICIES
                )
            if opening_texture:
                prior = counts[:, -1]
                proposals = (
                    opening_review.inspect(
                        root, paths, prior[:, 0], openings, reviewers[seed].reach, seed
                    )
                    if seed in reviewers
                    else None
                )
                counts = palette.combine(
                    prior, proposals, truth, policies=opening_review.POLICIES
                )
            if periodic_tint:
                prior = counts[:, -1]
                proposals = (
                    periodic_review.inspect(
                        root, paths, prior[:, 0], reviewers[seed], surface_reference
                    )
                    if seed in reviewers
                    else None
                )
                counts = palette.combine(
                    prior, proposals, truth, policies=periodic_review.POLICIES
                )
            if outline_agreement:
                prior = counts[:, -1]
                proposals = (
                    agreement_review.inspect(
                        paths, prior[:, 0], refined, reviewers[seed].unit
                    )
                    if seed in reviewers
                    else None
                )
                counts = palette.combine(
                    prior, proposals, truth, policies=agreement_review.POLICIES
                )
            if item_tone:
                prior = counts[:, -1]
                proposals = (
                    item_review.inspect(root, paths, prior[:, 0], seed)
                    if prepared is not None
                    else None
                )
                counts = palette.combine(
                    prior, proposals, truth, policies=item_review.POLICIES
                )
            if item_corruption:
                prior = counts[:, -1]
                proposals = (
                    corruption_review.inspect(root, paths, prior[:, 0], seed)
                    if prepared is not None
                    else None
                )
                counts = palette.combine(
                    prior, proposals, truth, policies=corruption_review.POLICIES
                )
            if end_pair:
                prior = counts[:, -1]
                proposals = (
                    end_pair_review.inspect(
                        root, paths, prior[:, 0], reviewers[seed], seed
                    )
                    if seed in reviewers
                    else None
                )
                counts = palette.combine(
                    prior, proposals, truth, policies=end_pair_review.POLICIES
                )
            if short_pair:
                prior = counts[:, -1]
                proposals = (
                    short_review.inspect(
                        root,
                        paths,
                        prior[:, 0],
                        reviewers[seed],
                        seed,
                        align=evidence_review.align if inventory_evidence else None,
                    )
                    if seed in reviewers
                    else None
                )
                counts = palette.combine(
                    prior, proposals, truth, policies=short_review.POLICIES
                )
            if inventory_evidence:
                prior = counts[:, -1]
                proposals = (
                    evidence_review.inspect(
                        root, paths, prior[:, 0], reviewers[seed], seed
                    )
                    if seed in reviewers
                    else None
                )
                counts = palette.combine(
                    prior, proposals, truth, policies=evidence_review.POLICIES
                )
            if surface_flow:
                prior = counts[:, -1]
                proposals = (
                    surface_review.inspect(root, paths, prior[:, 0], seed)
                    if prepared is not None
                    else None
                )
                counts = palette.combine(
                    prior, proposals, truth, policies=surface_review.POLICIES
                )
            if edge_tensor:
                prior = counts[:, -1]
                proposals = (
                    tensor_review.inspect(root, paths, prior[:, 0])
                    if prepared is not None
                    else None
                )
                counts = palette.combine(
                    prior, proposals, truth, policies=tensor_review.POLICIES
                )
            if region_flow:
                prior = counts[:, -1]
                proposals = (
                    region_flow_review.inspect(root, paths, prior[:, 0], seed)
                    if prepared is not None
                    else None
                )
                counts = palette.combine(
                    prior, proposals, truth, policies=region_flow_review.POLICIES
                )
            if region_spread:
                prior = counts[:, -1]
                proposals = (
                    spread_review.inspect(root, paths, prior[:, 0])
                    if prepared is not None
                    else None
                )
                counts = palette.combine(
                    prior, proposals, truth, policies=spread_review.POLICIES
                )
            if item_layers:
                prior = counts[:, -1]
                proposals = (
                    layer_review.inspect(root, paths, prior[:, 0], seed)
                    if prepared is not None
                    else None
                )
                counts = palette.combine(
                    prior, proposals, truth, policies=layer_review.POLICIES
                )
            if item_extent:
                prior = counts[:, -1]
                proposals = (
                    extent_review.inspect(
                        root, paths, prior[:, 0], seed, adaptive=adaptive_extent
                    )
                    if prepared is not None
                    else None
                )
                counts = palette.combine(
                    prior, proposals, truth, policies=extent_policies
                )
            if span_flow:
                prior = counts[:, -1]
                proposals = span_flow_review.inspect(root, paths, prior[:, 0], seed)
                counts = palette.combine(
                    prior, proposals, truth, policies=span_flow_review.POLICIES
                )
            if support_flow:
                prior = counts[:, -1]
                proposals = support_flow_review.inspect(root, paths, prior[:, 0], seed)
                counts = palette.combine(
                    prior, proposals, truth, policies=support_flow_review.POLICIES
                )
            if material_boundary:
                prior = counts[:, -1]
                proposals = boundary_review.inspect(prepared, prior[:, 0], seed)
                counts = palette.combine(
                    prior, proposals, truth, policies=boundary_review.POLICIES
                )
            if item_rings:
                prior = counts[:, -1]
                proposals = ring_review.inspect(root, paths, prior[:, 0], seed)
                counts = palette.combine(
                    prior, proposals, truth, policies=ring_review.POLICIES
                )
            rows.append(counts)
            report(f"{root.name} {seed}", counts, names)
            del predictions, truth
        del qualified
    for seed, rows in totals.items():
        report(f"all {seed}", np.concatenate(rows), categories)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument(
        "--item-rings",
        action="store_true",
        help="Inspect dark marks using learned radial appearance",
    )
    modes.add_argument(
        "--material-boundary",
        action="store_true",
        help="Estimate material displacement beyond healthy boundary variation",
    )
    modes.add_argument(
        "--support-flow",
        action="store_true",
        help="Inspect aligned supports using learned surface variation",
    )
    modes.add_argument(
        "--span-flow",
        action="store_true",
        help="Learn patch likelihoods along spans between discovered supports",
    )
    modes.add_argument(
        "--adaptive-extent",
        action="store_true",
        help="Estimate the smoothing scale of small warnings from healthy items",
    )
    modes.add_argument(
        "--item-extent",
        action="store_true",
        help="Re-estimate small outlines from pooled neural patch likelihoods",
    )
    modes.add_argument(
        "--item-layers",
        action="store_true",
        help="Require agreement among neural surface layer predictions on one item",
    )
    modes.add_argument(
        "--region-spread",
        action="store_true",
        help="Learn how much texture variation each region normally contains",
    )
    modes.add_argument(
        "--region-flow",
        action="store_true",
        help="Condition patch texture on automatically grouped regions",
    )
    modes.add_argument(
        "--edge-tensor",
        action="store_true",
        help="Learn directional edges around groups of repeated items",
    )
    modes.add_argument(
        "--surface-flow",
        action="store_true",
        help="Learn normal patch appearance between repeated items",
    )
    modes.add_argument(
        "--inventory-evidence",
        action="store_true",
        help="Recheck blank results with learned material and competing size evidence",
    )
    modes.add_argument(
        "--short-pair",
        action="store_true",
        help="Infer missing length from two visible ends and the remaining inventory",
    )
    modes.add_argument(
        "--end-pair",
        action="store_true",
        help="Learn whether both ends support a repeated size in the inventory",
    )
    modes.add_argument(
        "--item-corruption",
        action="store_true",
        help="Recognize local changes learned from synthetic item damage",
    )
    modes.add_argument(
        "--item-tone",
        action="store_true",
        help="Check unmarked items against learned color and position expectations",
    )
    modes.add_argument(
        "--outline-agreement",
        action="store_true",
        help="Refine material outlines with parallel edges or consistent graph cuts",
    )
    modes.add_argument(
        "--periodic-tint",
        action="store_true",
        help="Localize dim stains that repeat along a learned component axis",
    )
    modes.add_argument(
        "--opening-texture",
        action="store_true",
        help="Extend exposed regions along unexpectedly rough edges",
    )
    modes.add_argument(
        "--bent-rim",
        action="store_true",
        help="Recognize displaced rim material using simulated gaps and bends",
    )
    modes.add_argument(
        "--repeat-gap",
        action="store_true",
        help="Review unexpected breaks in recurring surface texture",
    )
    modes.add_argument(
        "--tint-context",
        action="store_true",
        help="Inspect rare color patches with synthetic cast training",
    )
    modes.add_argument(
        "--chroma-outline",
        action="store_true",
        help="Refine material outlines using simulated color changes",
    )
    modes.add_argument(
        "--shaft-direction",
        action="store_true",
        help="Resolve ambiguous missing attachments using intact free tips",
    )
    modes.add_argument(
        "--shaft-context",
        action="store_true",
        help="Recognize altered end surfaces from their adjoining shaft texture",
    )
    modes.add_argument(
        "--partial-pairs",
        action="store_true",
        help="Review leftover foreground when two contour levels agree",
    )
    modes.add_argument(
        "--inventory-strips",
        action="store_true",
        help="Inspect empty predictions for paired edges and unusual color populations",
    )
    modes.add_argument(
        "--color-direction",
        action="store_true",
        help="Follow nearby deviations in the same color direction as a rare patch",
    )
    modes.add_argument(
        "--refine-material",
        action="store_true",
        help="Refine connected material using color predicted from healthy texture",
    )
    modes.add_argument(
        "--edge-span",
        action="store_true",
        help="Estimate the edge scoring span from normal silhouette bends",
    )
    modes.add_argument(
        "--edge-depth",
        action="store_true",
        help="Estimate missing edge material from synthetic cuts in healthy outlines",
    )
    modes.add_argument(
        "--end-roles",
        action="store_true",
        help="Learn endpoint roles from normal aligned pairs to localize missing material",
    )
    modes.add_argument(
        "--inventory-conflicts",
        action="store_true",
        help="Resolve local inventory warnings using separately located parts",
    )
    modes.add_argument(
        "--surplus-profiles",
        action="store_true",
        help="Review extra compact parts using rotation-invariant appearance",
    )
    modes.add_argument(
        "--length-context",
        action="store_true",
        help="Separate mismatched lengths from damage on aligned surfaces",
    )
    modes.add_argument(
        "--paired-views",
        action="store_true",
        help="Inspect paired regions when normal attachments predict each other",
    )
    modes.add_argument(
        "--extra-material",
        action="store_true",
        help="Localize remaining material and identify a matching inventory partner",
    )
    modes.add_argument(
        "--pair-accounting",
        action="store_true",
        help="Review length warnings using leftover material and compact component damage",
    )
    modes.add_argument(
        "--template-radius",
        action="store_true",
        help="Inspect changes of scale relative to the learned component template",
    )
    modes.add_argument(
        "--outer-match",
        action="store_true",
        help="Match recurring parts without seeing the opening and review rare colors",
    )
    modes.add_argument(
        "--exposure-review",
        action="store_true",
        help="Inspect learned inventories for exposure of the exterior background",
    )
    modes.add_argument(
        "--registered-parts",
        action="store_true",
        help="Evaluate recurring components in their own registered coordinates",
    )
    modes.add_argument(
        "--material-memory",
        action="store_true",
        help="Compare missed material changes against disjoint healthy reference groups",
    )
    modes.add_argument(
        "--materials",
        action="store_true",
        help="Inspect learned material mixtures and local texture likelihoods",
    )
    modes.add_argument(
        "--pose",
        action="store_true",
        help="Inspect aligned object shapes within learned repeated compartments",
    )
    modes.add_argument(
        "--surfaces",
        action="store_true",
        help="Inspect repeated compartments with learned divider profiles and normal colors",
    )
    modes.add_argument(
        "--envelope",
        action="store_true",
        help="Refine broad variant warnings at observed component edges",
    )
    modes.add_argument(
        "--footprint",
        action="store_true",
        help="Limit missing-item warnings to learned compartment footprints",
    )
    modes.add_argument(
        "--extent",
        action="store_true",
        help="Learn the extent of partial loss of color along the component axis",
    )
    modes.add_argument(
        "--ingredients",
        action="store_true",
        help="Compare color and item mixtures within recurring regions",
    )
    modes.add_argument(
        "--spectrum",
        action="store_true",
        help="Review broad inventory warnings with normal patch spectra",
    )
    modes.add_argument(
        "--identity",
        action="store_true",
        help="Register component identity and variant warnings to the observed product",
    )
    modes.add_argument(
        "--pairs",
        action="store_true",
        help="Separate single missing members from whole-pair displacement",
    )
    modes.add_argument(
        "--attachments",
        action="store_true",
        help="Predict relative attachment heights from neighboring regions",
    )
    modes.add_argument(
        "--textures",
        action="store_true",
        help="Learn material identities in automatically subdivided regions",
    )
    modes.add_argument(
        "--mixture",
        action="store_true",
        help="Learn the mix of recurring items in a shared region",
    )
    modes.add_argument(
        "--spans",
        action="store_true",
        help="Compare the variant predicted by a gap and its neighbors",
    )
    modes.add_argument(
        "--votes",
        action="store_true",
        help="Compare the variant predicted by a part and the surrounding scene",
    )
    modes.add_argument(
        "--occupancy",
        action="store_true",
        help="Compare normal regional contents before and after patch recovery",
    )
    modes.add_argument(
        "--recover",
        action="store_true",
        help="Fill empty local predictions with a normal patch classifier",
    )
    modes.add_argument(
        "--local",
        action="store_true",
        help="Compare normal patch references after the gap check",
    )
    modes.add_argument(
        "--gap",
        action="store_true",
        help="Compare gap checks on empty weighted outlines",
    )
    modes.add_argument(
        "--outlines",
        action="store_true",
        help="Compare regional outline policies while retaining qualified inventory masks",
    )
    torch.set_num_threads(1)
    cv.setNumThreads(1)
    args = parser.parse_args()
    run(
        args.roots,
        refine=args.outlines,
        gap=args.gap,
        local=args.local,
        recover=args.recover,
        occupancy=args.occupancy,
        votes=args.votes,
        spans=args.spans,
        mixture=args.mixture,
        textures=args.textures,
        attachments=args.attachments,
        pairs=args.pairs,
        identity=args.identity,
        spectrum=args.spectrum,
        ingredients=args.ingredients,
        extent=args.extent,
        footprint=args.footprint,
        envelope=args.envelope,
        surfaces=args.surfaces,
        pose=args.pose,
        materials=args.materials,
        material_memory=args.material_memory,
        registered_parts=args.registered_parts,
        exposure_review=args.exposure_review,
        outer_match=args.outer_match,
        template_radius=args.template_radius,
        pair_accounting=args.pair_accounting,
        extra_material=args.extra_material,
        paired_views=args.paired_views,
        length_context=args.length_context,
        surplus_profiles=args.surplus_profiles,
        inventory_conflicts=args.inventory_conflicts,
        end_roles=args.end_roles,
        edge_depth=args.edge_depth,
        edge_span=args.edge_span,
        refine_material=args.refine_material,
        color_direction=args.color_direction,
        inventory_strips=args.inventory_strips,
        partial_pairs=args.partial_pairs,
        shaft_context=args.shaft_context,
        shaft_direction=args.shaft_direction,
        chroma_outline=args.chroma_outline,
        tint_context=args.tint_context,
        repeat_gap=args.repeat_gap,
        bent_rim=args.bent_rim,
        opening_texture=args.opening_texture,
        periodic_tint=args.periodic_tint,
        outline_agreement=args.outline_agreement,
        item_tone=args.item_tone,
        item_corruption=args.item_corruption,
        end_pair=args.end_pair,
        short_pair=args.short_pair,
        inventory_evidence=args.inventory_evidence,
        surface_flow=args.surface_flow,
        edge_tensor=args.edge_tensor,
        region_flow=args.region_flow,
        region_spread=args.region_spread,
        item_layers=args.item_layers,
        item_extent=args.item_extent,
        adaptive_extent=args.adaptive_extent,
        span_flow=args.span_flow,
        support_flow=args.support_flow,
        material_boundary=args.material_boundary,
        item_rings=args.item_rings,
    )

"""Compare counting and one-to-one assignment with identical grid predictions."""

import argparse
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from . import (
    site_color_pair,
    site_color_prediction,
    site_color_transfer,
    site_exposure,
    site_recheck,
    site_shortfall,
    site_strand,
    site_thread,
    site_thread_confidence,
)
from .data import load_normals, read
from .five_product_audit import COUNTS, audit
from .grid_context import describe
from .site_affinity import Affinity
from .site_agreement import Agreement
from .site_assortment import Assortment
from .site_attachment import Attachment
from .site_bend_rim import Bend
from .site_blend import Blend
from .site_cast import Cast
from .site_center_review import CenterReview
from .site_chroma import Chroma
from .site_chromatic_review import ColorReview, coherent
from .site_completion import Completion
from .site_conflict import Conflict
from .site_contact import Contact
from .site_continuity import Continuity
from .site_correspond_gate import Inventory
from .site_crease import Crease
from .site_cross_patch import Cross
from .site_cross_section import Section
from .site_curved import Curved
from .site_dark_detail import DarkDetail
from .site_debris import Debris
from .site_directed import Directed
from .site_direction import Direction
from .site_displacement import Displacement
from .site_enclosure import Enclosure
from .site_exterior import Exterior
from .site_field import Field
from .site_fine_support import FineSupport
from .site_furrow import Furrow
from .site_glint import Glint
from .site_grain import Grain
from .site_grid_evidence import GridEvidence
from .site_housing import Housing
from .site_imprint import Imprint
from .site_indent import Indent
from .site_inset import Inset
from .site_interior import Interior
from .site_interleaving import Interleaving
from .site_material_range import MaterialRange
from .site_missing_role import Missing
from .site_mixed import Mixed
from .site_motif import Motif
from .site_neighbor import Neighbor
from .site_omission import Omission
from .site_pair_review import PairReview
from .site_pallor import Pallor
from .site_pitch import Pitch
from .site_radial_texture import RadialTexture
from .site_recenter import Recenter
from .site_recess import Recess
from .site_region_mixture import Mixture
from .site_region_presence import Region
from .site_region_transfer import Transfer
from .site_remainder import Remainder
from .site_remnant import Review
from .site_rim_gap import RimGap
from .site_ring_scale import RingScale
from .site_rod import Rod
from .site_role_map import Roles
from .site_roughness import Roughness
from .site_satellite import Satellite
from .site_scar import Scar
from .site_segment import calibrate, evidence, fit, masks, samples, scores
from .site_shuffle import Shuffle
from .site_sliver import Sliver
from .site_span_partner import Span
from .site_split import Split
from .site_stationary_review import alternatives, stationary
from .site_step import Step
from .site_strip import Strip
from .site_surface_contrast import Surface
from .site_surplus import Surplus
from .site_terminal import Terminal
from .site_tile_texture import Texture
from .site_tinted import Tinted
from .site_twin import Twin
from .site_visible_link import VisibleLink
from .site_wave import WaveReview
from .site_wire_review import Filament
from .stationary import Stationary


def run(
    roots,
    *,
    mobile_only=True,
    review=False,
    color=False,
    layout=False,
    erase=False,
    span=False,
    cross=False,
    regional=False,
    mixture=False,
    observe=None,
    transfer=False,
    field=False,
    inset=False,
    enclosure=False,
    assortment=False,
    texture=False,
    interleaving=False,
    radial=False,
    centers=False,
    material_range=False,
    fine_support=False,
    visible_link=False,
    exterior=False,
    ring_scale=False,
    grid_evidence=False,
    rim_gap=False,
    directed=False,
    remainder=False,
    surplus=False,
    wave_review=False,
    strips=False,
    indent=False,
    debris=False,
    chroma_review=False,
    rods=False,
    continuity=False,
    filaments=False,
    housing=False,
    attachments=False,
    slivers=False,
    imprint=False,
    blend=False,
    terminals=False,
    recenter=False,
    conflicts=False,
    twins=False,
    completion=False,
    recheck=False,
    shortfall=False,
    pitch=False,
    bend=False,
    tinted=False,
    crease=False,
    direction=False,
    scar=False,
    neighbor=False,
    omission=False,
    step=False,
    shuffle=False,
    split=False,
    affinity=False,
    ownership=False,
    satellite=False,
    contact=False,
    glint=False,
    cast=False,
    recess=False,
    thread=False,
    strand=False,
    continuity_score=False,
    color_pair=False,
    color_prediction=False,
    surface_contrast=False,
    exposure=False,
    pair_review=False,
    dark_detail=False,
    interior=False,
    curved=False,
    mixed=False,
    furrow=False,
    role_map=False,
    missing_role=False,
    displacement=False,
    motif=False,
    roughness=False,
    grain=False,
    pallor=False,
    cross_section=False,
    color_transfer=False,
):
    if len(roots) != 5 or {r.name for r in roots} != COUNTS.keys():
        raise ValueError("Supply the five collections")
    cross_section = cross_section or color_transfer
    pallor = pallor or cross_section
    grain = grain or pallor
    roughness = roughness or grain
    motif = motif or roughness
    displacement = displacement or motif
    missing_role = missing_role or displacement
    role_map = role_map or missing_role
    furrow = furrow or role_map
    mixed = mixed or furrow
    curved = curved or mixed
    interior = interior or curved
    dark_detail = dark_detail or interior
    pair_review = pair_review or dark_detail
    exposure = exposure or pair_review
    color_prediction = color_prediction or surface_contrast or exposure
    color_pair = color_pair or color_prediction
    continuity_score = continuity_score or color_pair
    strand = strand or continuity_score
    thread = thread or strand
    recess = recess or thread
    cast = cast or recess
    glint = glint or cast
    contact = contact or glint
    satellite = satellite or contact
    ownership = ownership or satellite
    affinity = affinity or ownership
    split = split or affinity
    shuffle = shuffle or split
    step = step or shuffle
    omission = omission or step
    neighbor = neighbor or omission
    scar = scar or neighbor
    direction = direction or scar
    crease = crease or direction
    tinted = tinted or crease
    bend = bend or tinted
    pitch = pitch or bend
    shortfall = shortfall or pitch
    recheck = recheck or shortfall
    completion = completion or recheck
    twins = twins or completion
    conflicts = conflicts or twins
    recenter = recenter or conflicts
    terminals = terminals or recenter
    blend = blend or terminals
    imprint = imprint or blend
    slivers = slivers or imprint
    attachments = attachments or slivers
    housing = housing or attachments
    filaments = filaments or housing
    continuity = continuity or filaments
    rods = rods or continuity
    chroma_review = chroma_review or rods
    debris = debris or chroma_review
    indent = indent or debris
    strips = strips or indent
    wave_review = wave_review or strips
    surplus = surplus or wave_review
    remainder = remainder or surplus
    directed = directed or remainder
    rim_gap = rim_gap or directed
    grid_evidence = grid_evidence or rim_gap
    ring_scale = ring_scale or grid_evidence
    exterior = exterior or ring_scale
    visible_link = visible_link or exterior
    fine_support = fine_support or visible_link
    material_range = material_range or fine_support
    centers = centers or material_range
    radial = radial or centers
    interleaving = interleaving or radial
    texture = texture or interleaving
    assortment = assortment or texture
    enclosure = enclosure or assortment
    inset = inset or enclosure
    field = field or inset
    transfer = transfer or field
    mixture = mixture or transfer
    regional = regional or mixture
    cross = cross or regional
    span = span or cross
    erase = erase or span
    layout = layout or erase
    color = color or layout
    review = review or color
    groups = {}
    color_models = {}
    prediction_models = {}
    surfaces = {}
    exposure_models = {}
    pair_reviews = {}
    dark_models = {}
    interior_models = {}
    curved_models = {}
    mixed_models = {}
    furrow_models = {}
    role_models = {}
    missing_models = {}
    displacement_models = {}
    motif_models = {}
    roughness_models = {}
    grain_models = {}
    pallor_models = {}
    section_models = {}
    transfer_views = {}
    transfer_models = {}
    line_records = {}
    strip_samples = []
    strip_rng = np.random.default_rng(42)
    seeds = (42, 7)
    for root in roots:
        train, val = [load_normals(root / g / "good") for g in ("train", "validation")]
        if color_pair:
            reference = site_color_pair.reference(train, val)
            color_models[root] = site_color_pair.fit_reference(reference, seeds)
            if color_prediction:
                prediction_models[root] = site_color_prediction.learn(reference, seeds)
            del reference
        if thread:
            line_records[root] = site_thread.collect_images(train, val)
        if strand:
            strip_samples.append(site_strand.samples(train, strip_rng))
        support = FineSupport.learn(train, val) if fine_support else None
        inventories = []
        for seed in seeds:
            inventory, stats = Inventory.learn(
                train, val, seed, mobile_only=mobile_only, return_sites=layout
            )
            fixed = None
            if layout and len(stats) == 3 and stats[0] == "stationary":
                fixed = stationary(train, val, stats[2], seed)
                stats = (*stats[:2], fixed is not None)
            print(root.name, seed, stats, inventory is not None, flush=True)
            reviewer = (
                Review.learn(train, val, inventory, seed)
                if review and inventory
                else None
            )
            tint = ColorReview.learn(train, val, seed) if color else None
            structure = (
                Stationary.learn(train, val, seed)
                if erase and fixed is not None
                else None
            )
            if erase:
                print(root.name, seed, "structure", structure is not None, flush=True)
            length = (
                Span.learn(train, val, seed) if span and inventory is not None else None
            )
            link = Cross.learn(train, val, seed) if cross else None
            regions = Region.learn(train, val, seed) if regional else None
            mix = (
                Mixture(regions.box, train, val, seed)
                if mixture and regions and regions.box
                else None
            )
            tr = Transfer(regions, train, val, seed) if transfer and mix else None
            boundary = Field.learn(regions, train, val, seed) if field else None
            inner = Inset.learn(regions, train, val, seed) if inset else None
            area_check = (
                Enclosure.learn(inventory, length, train, val, seed)
                if enclosure
                else None
            )
            mix_check = (
                Assortment.learn(regions, train, val, seed) if assortment else None
            )
            surface = Texture.learn(tr, train, val, seed) if texture else None
            order = Interleaving.learn(tr, val) if interleaving else None
            local_texture = (
                RadialTexture.learn(mix_check, tr, train, val, seed) if radial else None
            )
            center_check = (
                CenterReview.learn(mix_check, train, val, seed) if centers else None
            )
            material_check = (
                MaterialRange.learn(tr, mix_check, train, val)
                if material_range
                else None
            )
            visible = (
                VisibleLink.learn(link, train, val, seed) if visible_link else None
            )
            outside = Exterior.learn(area_check, train, val, seed) if exterior else None
            scale_check = (
                RingScale.learn(area_check, train, val, seed) if ring_scale else None
            )
            grid_check = (
                GridEvidence.learn(area_check, outside, val) if grid_evidence else None
            )
            gap_check = RimGap.learn(area_check, train, val, seed) if rim_gap else None
            directed_check = (
                Directed.learn(fixed, train, val, seed) if directed else None
            )
            remaining = (
                Remainder.learn(directed_check, fixed, train, val)
                if remainder
                else None
            )
            surplus_check = (
                Surplus.learn(area_check, train, val, seed) if surplus else None
            )
            waves = (
                WaveReview.learn(area_check, train, val, seed) if wave_review else None
            )
            strip_check = Strip.learn(area_check, train, val, seed) if strips else None
            indent_check = Indent.learn(outside, train, val, seed) if indent else None
            debris_check = (
                Debris.learn(area_check, train, val, seed) if debris else None
            )
            chroma_check = (
                Chroma.learn(area_check, train, val, seed) if chroma_review else None
            )
            rod_check = Rod.learn(area_check, train, val, seed) if rods else None
            continuity_check = (
                Continuity.learn(visible, train, val) if continuity else None
            )
            filament_check = (
                Filament.learn(visible, train, val, seed) if filaments else None
            )
            housing_check = (
                Housing.learn(visible, train, val, seed) if housing else None
            )
            attachment_check = Attachment.learn(visible, val) if attachments else None
            sliver_check = Sliver.learn(inner, train, val, seed) if slivers else None
            imprint_check = Imprint.learn(inner, train, val, seed) if imprint else None
            blend_check = (
                Blend.learn(imprint_check, boundary, train, val, seed)
                if blend
                else None
            )
            terminal_check = (
                Terminal.learn(rod_check, train, val, seed) if terminals else None
            )
            center_review = (
                Recenter.learn(surplus_check, train, val, seed) if recenter else None
            )
            conflict_check = (
                Conflict.learn(outside, center_review, train, val)
                if conflicts
                else None
            )
            twin_check = Twin.learn(length, train, seed) if twins else None
            completion_check = Completion.learn(length, seed) if completion else None
            pitch_check = Pitch.learn(length, train, val, seed) if pitch else None
            bend_check = Bend.learn(area_check, train, val, seed) if bend else None
            tinted_check = (
                Tinted.learn(area_check, train, val, seed) if tinted else None
            )
            crease_check = Crease.learn(area_check, train, seed) if crease else None
            direction_check = (
                Direction.learn(rod_check, train, val, seed) if direction else None
            )
            scar_check = Scar.learn(mix_check, train, val, seed) if scar else None
            neighbor_check = Neighbor.learn(train, val, seed) if neighbor else None
            omission_check = Omission.learn(tr, train, val, seed) if omission else None
            step_check = Step.learn(visible, train, val, seed) if step else None
            shuffle_check = Shuffle.learn(train, val, seed) if shuffle else None
            split_check = Split.learn(scar_check, train, val, seed) if split else None
            affinity_check = (
                Affinity.learn(mix_check, split_check, train, val, seed, soft=ownership)
                if affinity
                else None
            )
            satellite_check = Satellite.learn(train, val, seed) if satellite else None
            contact_check = (
                Contact.learn(visible, train, val, seed) if contact else None
            )
            glint_check = Glint.learn(split_check, train, val, seed) if glint else None
            if pair_review:
                pair_reviews[root, seed] = PairReview.learn(train, val, seed)
            if dark_detail:
                dark_models[root, seed] = DarkDetail.learn(train, val, seed)
            if exposure:
                exposure_models[root, seed] = site_exposure.learn(train, val, seed)
            if interior:
                if curved:
                    curved_models[root, seed] = Curved.learn(
                        exposure_models[root, seed], train, val, seed
                    )
                if mixed:
                    mixed_models[root, seed] = Mixed.learn(
                        curved_models[root, seed], train, val, seed
                    )
                if furrow:
                    furrow_models[root, seed] = Furrow.learn(
                        exposure_models[root, seed], train, val, seed
                    )
                if role_map:
                    role_models[root, seed] = Roles.learn(
                        exposure_models[root, seed], train, val, seed
                    )
                if missing_role:
                    missing_models[root, seed] = Missing.learn(
                        role_models[root, seed], train, val, seed
                    )
                if displacement:
                    displacement_models[root, seed] = Displacement.learn(
                        blend_check, train, val, seed
                    )
                if motif:
                    motif_models[root, seed] = Motif.learn(
                        displacement_models[root, seed], train, val, seed
                    )
                if roughness:
                    roughness_models[root, seed] = Roughness.learn(
                        exposure_models[root, seed], train, val, seed
                    )
                if grain:
                    grain_models[root, seed] = Grain.learn(
                        exposure_models[root, seed], train, val, seed
                    )
                if pallor:
                    pallor_models[root, seed] = Pallor.learn(
                        blend_check, train, val, seed
                    )
                if cross_section:
                    section_models[root, seed] = Section.learn(
                        visible, train, val, seed
                    )
                if color_transfer:
                    transfer_views[root, seed] = (blend_check, visible)
                interior_models[root, seed] = Interior.learn(
                    exposure_models[root, seed], train, val, seed
                )
            if surface_contrast:
                surfaces[root, seed] = Surface.learn(glint_check, train, val)
            cast_check = Cast.learn(glint_check, train, val, seed) if cast else None
            recess_check = Recess.learn(train, val, seed) if recess else None
            inventories.append(
                (
                    inventory,
                    reviewer,
                    tint,
                    fixed,
                    structure,
                    length,
                    link,
                    regions,
                    mix,
                    tr,
                    boundary,
                    inner,
                    area_check,
                    mix_check,
                    surface,
                    order,
                    local_texture,
                    center_check,
                    material_check,
                    support,
                    visible,
                    outside,
                    scale_check,
                    grid_check,
                    gap_check,
                    directed_check,
                    remaining,
                    surplus_check,
                    waves,
                    strip_check,
                    indent_check,
                    debris_check,
                    chroma_check,
                    rod_check,
                    continuity_check,
                    filament_check,
                    housing_check,
                    attachment_check,
                    sliver_check,
                    imprint_check,
                    blend_check,
                    terminal_check,
                    center_review,
                    conflict_check,
                    twin_check,
                    completion_check,
                    pitch_check,
                    bend_check,
                    tinted_check,
                    crease_check,
                    direction_check,
                    scar_check,
                    neighbor_check,
                    omission_check,
                    step_check,
                    shuffle_check,
                    split_check,
                    affinity_check,
                    satellite_check,
                    contact_check,
                    glint_check,
                    cast_check,
                    recess_check,
                )
            )
        model = Agreement(np.stack([describe(im) for im in train]))
        groups[root] = (
            model,
            samples(model, np.stack([describe(im) for im in val])),
            inventories,
        )
        del train, val
    names = ("base", "count", "matched", "gap", "guarded")
    if review:
        names += ("intact", "hidden", "joint", "local", "deficit")
    if color:
        names += ("grid_color", "deficit_color")
    if layout:
        names += ("coherent", "override", "occupancy")
    if erase:
        names += ("erasure",)
    if span:
        names += ("dense", "partner", "dense_missing", "partner_missing")
    if cross:
        names += (
            "other",
            "pairs",
            "continuous",
            "shuffled",
            "patch",
            "pairs_global",
            "patch_global",
        )
    if regional:
        names += ("variant", "classic", "minimum", "margin", "half", "supplement")
    if mixture:
        names += Mixture.names
    if transfer:
        names += Transfer.comparisons
    if field:
        names += Field.names
    if inset:
        names += Inset.names
    if enclosure:
        names += Enclosure.names
    if assortment:
        names += Assortment.names
    if texture:
        names += Texture.names
    if interleaving:
        names += Interleaving.names
    if radial:
        names += RadialTexture.names
    if centers:
        names += CenterReview.names
    if material_range:
        names += MaterialRange.names
    if fine_support:
        names += FineSupport.names
    if visible_link:
        names += VisibleLink.names
    if exterior:
        names += Exterior.names
    if ring_scale:
        names += RingScale.names
    if grid_evidence:
        names += GridEvidence.names
    if rim_gap:
        names += RimGap.names
    if directed:
        names += Directed.names
    if remainder:
        names += Remainder.names
    if surplus:
        names += Surplus.names
    if wave_review:
        names += WaveReview.names
    if strips:
        names += Strip.names
    if indent:
        names += Indent.names
    if debris:
        names += Debris.names
    if chroma_review:
        names += Chroma.names
    if rods:
        names += Rod.names
    if continuity:
        names += Continuity.names
    if filaments:
        names += Filament.names
    if housing:
        names += Housing.names
    if attachments:
        names += Attachment.names
    if slivers:
        names += Sliver.names
    if imprint:
        names += Imprint.names
    if blend:
        names += Blend.names
    if terminals:
        names += Terminal.names
    if recenter:
        names += Recenter.names
    if conflicts:
        names += Conflict.names
    if twins:
        names += Twin.names
    if completion:
        names += Completion.names
    if recheck:
        names += site_recheck.names
    if shortfall:
        names += site_shortfall.names
    if pitch:
        names += Pitch.names
    if bend:
        names += Bend.names
    if tinted:
        names += Tinted.names
    if crease:
        names += Crease.names
    if direction:
        names += Direction.names
    if scar:
        names += Scar.names
    if neighbor:
        names += Neighbor.names
    if omission:
        names += Omission.names
    if step:
        names += Step.names
    if shuffle:
        names += Shuffle.names
    if split:
        names += Split.names
    if affinity:
        names += Affinity.ownership_names if ownership else Affinity.names
    if satellite:
        names += Satellite.names
    if contact:
        names += Contact.names
    if glint:
        names += Glint.names
    if cast:
        names += Cast.names
    if recess:
        names += Recess.names
    if thread:
        names += site_thread.NAMES
        line_models = {s: site_thread.shared(line_records, s) for s in seeds}
    if strand:
        names += site_strand.NAMES
        bank = torch.cat(strip_samples)
        strip_samples.clear()
        strip_nets = {s: site_strand.fit(bank, s) for s in seeds}
        del bank
    if continuity_score:
        names += site_thread_confidence.NAMES
    if color_pair:
        names += site_color_pair.NAMES
    if color_prediction:
        names += site_color_prediction.NAMES
    if surface_contrast:
        names += Surface.names
    if exposure:
        names += site_exposure.NAMES
    if pair_review:
        names += PairReview.names
    if dark_detail:
        names += DarkDetail.names
    if interior:
        names += Interior.names
    if curved:
        names += Curved.names
    if mixed:
        names += Mixed.names
    if furrow:
        names += Furrow.names
    if role_map:
        names += Roles.names
    if missing_role:
        names += Missing.names
    if displacement:
        names += Displacement.names
    if motif:
        names += Motif.names
    if roughness:
        names += Roughness.names
    if grain:
        names += Grain.names
    if pallor:
        names += Pallor.names
    if cross_section:
        names += Section.names
    if color_transfer:
        names += tuple("transfer_" + mode for mode in site_color_transfer.OUTPUTS)
        for seed in seeds:
            transfer_models.update(
                site_color_transfer.learn(transfer_views, roots, seed)
            )
    records = {(seed, n): {} for seed in seeds for n in names}
    for root, (model, (clean, _, _), inventories) in groups.items():
        if continuity_score:
            healthy = (
                read(p)
                for subset in ("train", "validation")
                for p in sorted((root / subset / "good").glob("*.png"))
            )
            pair_limits = site_thread_confidence.calibrate(
                healthy, {s: line_models[s][root] for s in seeds}, strip_nets
            )
        training = [v for r, (_, v, _) in groups.items() if r != root]
        nets = [(fit(training, seed), False) for seed in seeds]
        limits = calibrate(scores(clean, nets))
        for record in records.values():
            record[root.name] = {}
        for path in sorted(root.glob("test/*/*.png")):
            im = read(path)
            s = scores(evidence(model, describe(im))[None], nets)[0]
            base = list(masks(s, limits, im.shape[:2]))[2:]
            group = path.parent.name
            truth = (
                load_mask(root, group, path, im.shape[:2])
                if group != "good"
                else np.zeros(im.shape[:2], bool)
            )
            for seed, (
                inv,
                reviewer,
                tint,
                fixed,
                structure,
                length,
                link,
                regions,
                mix,
                tr,
                boundary,
                inner,
                area_check,
                mix_check,
                surface,
                order,
                local_texture,
                center_check,
                material_check,
                support,
                visible,
                outside,
                scale_check,
                grid_check,
                gap_check,
                directed_check,
                remaining,
                surplus_check,
                waves,
                strip_check,
                indent_check,
                debris_check,
                chroma_check,
                rod_check,
                continuity_check,
                filament_check,
                housing_check,
                attachment_check,
                sliver_check,
                imprint_check,
                blend_check,
                terminal_check,
                center_review,
                conflict_check,
                twin_check,
                completion_check,
                pitch_check,
                bend_check,
                tinted_check,
                crease_check,
                direction_check,
                scar_check,
                neighbor_check,
                omission_check,
                step_check,
                shuffle_check,
                split_check,
                affinity_check,
                satellite_check,
                contact_check,
                glint_check,
                cast_check,
                recess_check,
            ), mask in zip(seeds, inventories, base, strict=True):
                options = inv.options(im, mask) if inv else [mask] * 4
                if review:
                    options += (
                        reviewer.options(im, inv, mask, options[1])
                        if reviewer
                        else [mask] * 5
                    )
                if color:
                    prior = options[-1]
                    stain = tint.mask(im)
                    options += [mask | stain, prior | stain]
                if layout:
                    options += alternatives(im, fixed, prior, coherent(stain))
                if erase:
                    missing = structure.predict(im) if structure is not None else None
                    options.append(
                        options[-1] if missing is None else options[-1] | missing
                    )
                if span:
                    options += (
                        length.options(im, options[-1], inv.region)
                        if length
                        else [options[-1]] * 4
                    )
                if cross:
                    previous = options[-2]
                    options += link.options(im, previous) if link else [previous] * 7
                if regional:
                    options += (
                        regions.options(im, options[-1])
                        if regions
                        else [options[-1]] * 6
                    )
                if mixture:
                    baseline = options[names.index("classic") - 1]
                    options += (
                        mix.options(im, baseline)
                        if mix
                        else [baseline] * len(Mixture.names)
                    )
                if transfer:
                    options += (
                        tr.compare(
                            im,
                            baseline,
                            options[-1],
                            options[names.index("surplus") - 1],
                        )
                        if tr
                        else [options[-1]] * len(Transfer.comparisons)
                    )
                if field:
                    options += (
                        boundary.options(im, options[-1])
                        if boundary
                        else [options[-1]] * len(Field.names)
                    )
                if inset:
                    options += (
                        inner.options(im, options[-1])
                        if inner
                        else [options[-1]] * len(Inset.names)
                    )
                if enclosure:
                    options += (
                        area_check.options(im, options[-1])
                        if area_check
                        else [options[-1]] * len(Enclosure.names)
                    )
                if assortment:
                    options += (
                        mix_check.options(im, options[-1])
                        if mix_check
                        else [options[-1]] * len(Assortment.names)
                    )
                if texture:
                    options += (
                        surface.options(im, options[-1])
                        if surface
                        else [options[-1]] * len(Texture.names)
                    )
                if interleaving:
                    options += (
                        order.options(im, options[-1])
                        if order
                        else [options[-1]] * len(Interleaving.names)
                    )
                if radial:
                    options += (
                        local_texture.options(im, options[-1])
                        if local_texture
                        else [options[-1]] * len(RadialTexture.names)
                    )
                if centers:
                    options += (
                        center_check.options(im, options[-1])
                        if center_check
                        else [options[-1]] * len(CenterReview.names)
                    )
                if material_range:
                    options += (
                        material_check.options(im, options[-1])
                        if material_check
                        else [options[-1]] * len(MaterialRange.names)
                    )
                if fine_support:
                    options += support.options(
                        im, options[-1], mask, options[names.index("patch_global") - 1]
                    )
                if visible_link:
                    before_visible = options[-1]
                    options += (
                        visible.options(im, options[-1])
                        if visible
                        else [options[-1]] * len(VisibleLink.names)
                    )
                if exterior:
                    options += (
                        outside.options(im, options[-1])
                        if outside
                        else [options[-1]] * len(Exterior.names)
                    )
                if ring_scale:
                    options += (
                        scale_check.options(im, options[-1])
                        if scale_check
                        else [options[-1]] * len(RingScale.names)
                    )
                if grid_evidence:
                    options += (
                        grid_check.options(
                            im,
                            options[-1],
                            mask,
                            options[names.index("patch_global") - 1],
                            options[names.index("exterior") - 1],
                        )
                        if grid_check
                        else [options[-1]] * len(GridEvidence.names)
                    )
                if rim_gap:
                    options += (
                        gap_check.options(
                            im,
                            options[-1],
                            options[names.index("exterior") - 1],
                            options[names.index("ring_scale") - 1],
                        )
                        if gap_check
                        else [options[-1]] * len(RimGap.names)
                    )
                if directed:
                    before_direction = options[-1]
                    options += (
                        directed_check.options(im, options[-1])
                        if directed_check
                        else [options[-1]] * len(Directed.names)
                    )
                if remainder:
                    options += (
                        remaining.options(im, options[-1], before_direction)
                        if remaining
                        else [options[-1]] * len(Remainder.names)
                    )
                if surplus:
                    options += (
                        surplus_check.options(im, options[-1])
                        if surplus_check
                        else [options[-1]] * len(Surplus.names)
                    )
                if wave_review:
                    options += (
                        waves.options(im, options[-1])
                        if waves
                        else [options[-1]] * len(WaveReview.names)
                    )
                if strips:
                    options += (
                        strip_check.options(im, options[-1])
                        if strip_check
                        else [options[-1]] * len(Strip.names)
                    )
                if indent:
                    options += (
                        indent_check.options(im, options[-1])
                        if indent_check
                        else [options[-1]] * len(Indent.names)
                    )
                if debris:
                    options += (
                        debris_check.options(im, options[-1])
                        if debris_check
                        else [options[-1]] * len(Debris.names)
                    )
                if chroma_review:
                    options += (
                        chroma_check.options(im, options[-1])
                        if chroma_check
                        else [options[-1]] * len(Chroma.names)
                    )
                if rods:
                    options += (
                        rod_check.options(im, options[-1])
                        if rod_check
                        else [options[-1]] * len(Rod.names)
                    )
                if continuity:
                    options += (
                        continuity_check.options(im, options[-1], before_visible)
                        if continuity_check
                        else [options[-1]] * len(Continuity.names)
                    )
                if filaments:
                    options += (
                        filament_check.options(im, options[-1])
                        if filament_check
                        else [options[-1]] * len(Filament.names)
                    )
                if housing:
                    options += (
                        housing_check.options(im, options[-1])
                        if housing_check
                        else [options[-1]] * len(Housing.names)
                    )
                if attachments:
                    options += (
                        attachment_check.options(im, options[-1])
                        if attachment_check
                        else [options[-1]] * len(Attachment.names)
                    )
                if slivers:
                    options += (
                        sliver_check.options(im, options[-1])
                        if sliver_check
                        else [options[-1]] * len(Sliver.names)
                    )
                if imprint:
                    options += (
                        imprint_check.options(im, options[-1])
                        if imprint_check
                        else [options[-1]] * len(Imprint.names)
                    )
                if blend:
                    options += (
                        blend_check.options(im, options[-1])
                        if blend_check
                        else [options[-1]] * len(Blend.names)
                    )
                if terminals:
                    options += (
                        terminal_check.options(im, options[-1])
                        if terminal_check
                        else [options[-1]] * len(Terminal.names)
                    )
                if recenter:
                    options += (
                        center_review.options(im, options[-1])
                        if center_review
                        else [options[-1]] * len(Recenter.names)
                    )
                if conflicts:
                    options += (
                        conflict_check.options(im, options[-1])
                        if conflict_check
                        else [options[-1]] * len(Conflict.names)
                    )
                if twins:
                    options += (
                        twin_check.options(im, options[-1])
                        if twin_check
                        else [options[-1]] * len(Twin.names)
                    )
                if completion:
                    history = dict(
                        zip(
                            names[: len(options) + 1],
                            [mask, *options],
                            strict=True,
                        )
                    )
                    options += (
                        completion_check.options(options[-1], history)
                        if completion_check
                        else [options[-1]] * len(Completion.names)
                    )
                if recheck:
                    options += site_recheck.options(
                        twin_check,
                        debris_check,
                        im,
                        options[-1],
                        history["erasure"],
                        history["dense"],
                    )
                if shortfall:
                    options += site_shortfall.options(
                        twin_check, area_check, im, options[-1]
                    )
                if pitch:
                    options += (
                        pitch_check.options(im, options[-1])
                        if pitch_check
                        else [options[-1]] * len(Pitch.names)
                    )
                if bend:
                    options.extend(
                        bend_check.options(im, options[-1])
                        if bend_check
                        else [options[-1]] * len(Bend.names)
                    )
                if tinted:
                    options.extend(
                        tinted_check.options(im, options[-1])
                        if tinted_check
                        else [options[-1]] * len(Tinted.names)
                    )
                if crease:
                    options.extend(
                        crease_check.options(im, options[-1])
                        if crease_check
                        else [options[-1]] * len(Crease.names)
                    )
                if direction:
                    options.extend(
                        direction_check.options(im, options[-1])
                        if direction_check
                        else [options[-1]] * len(Direction.names)
                    )
                if scar:
                    options.extend(
                        scar_check.options(im, options[-1])
                        if scar_check
                        else [options[-1]] * len(Scar.names)
                    )
                if neighbor:
                    options.extend(
                        neighbor_check.options(im, options[-1])
                        if neighbor_check
                        else [options[-1]] * len(Neighbor.names)
                    )
                if omission:
                    options.extend(
                        omission_check.options(im, options[-1])
                        if omission_check
                        else [options[-1]] * len(Omission.names)
                    )
                if step:
                    options.extend(
                        step_check.options(im, options[-1])
                        if step_check
                        else [options[-1]] * len(Step.names)
                    )
                if shuffle:
                    options.extend(
                        shuffle_check.options(im, options[-1])
                        if shuffle_check
                        else [options[-1]] * len(Shuffle.names)
                    )
                if split:
                    options.extend(
                        split_check.options(im, options[-1])
                        if split_check
                        else [options[-1]] * len(Split.names)
                    )
                if affinity:
                    # Compare both decision methods on the same incoming masks.
                    before_split = options[-1 - len(Split.names)]
                    options.extend(
                        affinity_check.options(im, before_split)
                        if affinity_check
                        else [before_split] * len(Affinity.names)
                    )
                if satellite:
                    options.extend(
                        satellite_check.options(im, options[-1])
                        if satellite_check
                        else [options[-1]] * len(Satellite.names)
                    )
                if contact:
                    options.extend(
                        contact_check.options(im, options[-1])
                        if contact_check
                        else [options[-1]] * len(Contact.names)
                    )
                if glint:
                    before_glint = options[-1]
                    options.extend(
                        glint_check.options(im, options[-1])
                        if glint_check
                        else [options[-1]] * len(Glint.names)
                    )
                if cast:
                    options.extend(
                        cast_check.options(im, before_glint, options[-1])
                        if cast_check
                        else [options[-1]] * len(Cast.names)
                    )
                if recess:
                    options.extend(
                        recess_check.options(im, options[-1])
                        if recess_check
                        else [options[-1]] * len(Recess.names)
                    )
                if thread:
                    before_thread = options[-1]
                    options.extend(
                        site_thread.options(line_models[seed][root], im, options[-1])
                    )
                if strand:
                    options.extend(
                        site_strand.options(
                            line_models[seed][root],
                            strip_nets[seed],
                            im,
                            before_thread,
                            options[-1],
                        )
                    )
                if continuity_score:
                    options.extend(
                        site_thread_confidence.options(
                            line_models[seed][root],
                            strip_nets[seed],
                            pair_limits[seed],
                            im,
                            options[-1],
                        )
                    )
                if color_pair:
                    before_color = options[-1]
                    options.extend(
                        site_color_pair.options(
                            color_models[root], seed, im, options[-1]
                        )
                    )
                if color_prediction:
                    options.extend(
                        site_color_prediction.options(
                            prediction_models[root], seed, im, before_color
                        )
                    )
                if exposure:
                    before_exposure = options[-1]
                if surface_contrast:
                    surface = surfaces[root, seed]
                    options.extend(
                        surface.options(im, options[-1])
                        if surface
                        else [options[-1]] * len(Surface.names)
                    )
                if exposure:
                    options.extend(
                        site_exposure.options(
                            exposure_models[root, seed], im, before_exposure
                        )
                    )
                if pair_review:
                    checker = pair_reviews[root, seed]
                    prior = options[-1]
                    options.extend(
                        checker.options(im, prior)
                        if checker
                        else [prior] * len(PairReview.names)
                    )
                if dark_detail:
                    detail = dark_models[root, seed]
                    prior = options[-1]
                    options.extend(
                        detail.options(im, prior)
                        if detail
                        else [prior] * len(DarkDetail.names)
                    )
                if interior:
                    inspector = interior_models[root, seed]
                    prior = options[-1]
                    options.extend(
                        inspector.options(im, prior)
                        if inspector
                        else [prior] * len(Interior.names)
                    )
                if curved:
                    curve_model = curved_models[root, seed]
                    prior = options[-1]
                    options.extend(
                        curve_model.options(im, prior)
                        if curve_model
                        else [prior] * len(Curved.names)
                    )
                if mixed:
                    # Compare all variants with the same pre-curve prediction.
                    mixed_model = mixed_models[root, seed]
                    options.extend(
                        mixed_model.options(im, prior)
                        if mixed_model
                        else [prior] * len(Mixed.names)
                    )
                if furrow:
                    trough = furrow_models[root, seed]
                    prior = options[-1]
                    options.extend(
                        trough.options(im, prior)
                        if trough
                        else [prior] * len(Furrow.names)
                    )
                if role_map:
                    roles = role_models[root, seed]
                    prior = options[-1]
                    options.extend(
                        roles.options(im, prior)
                        if roles
                        else [prior] * len(Roles.names)
                    )
                if missing_role:
                    missing = missing_models[root, seed]
                    prior = options[-1]
                    options.extend(
                        missing.options(im, prior)
                        if missing
                        else [prior] * len(Missing.names)
                    )
                if displacement:
                    move = displacement_models[root, seed]
                    prior = options[-1]
                    options.extend(
                        move.options(im, prior)
                        if move
                        else [prior] * len(Displacement.names)
                    )
                if motif:
                    pattern = motif_models[root, seed]
                    prior = options[-1]
                    options.extend(
                        pattern.options(im, prior)
                        if pattern
                        else [prior] * len(Motif.names)
                    )
                if roughness:
                    texture_check = roughness_models[root, seed]
                    prior = options[-1]
                    options.extend(
                        texture_check.options(im, prior)
                        if texture_check
                        else [prior] * len(Roughness.names)
                    )
                if grain:
                    grain_check = grain_models[root, seed]
                    prior = options[-1]
                    options.extend(
                        grain_check.options(im, prior)
                        if grain_check
                        else [prior] * len(Grain.names)
                    )
                if pallor:
                    before_transfer = options[-1]
                    pallor_check = pallor_models[root, seed]
                    prior = options[-1]
                    options.extend(
                        pallor_check.options(im, prior)
                        if pallor_check
                        else [prior] * len(Pallor.names)
                    )
                if cross_section:
                    section_check = section_models[root, seed]
                    prior = options[-1]
                    options.extend(
                        section_check.options(im, prior)
                        if section_check
                        else [prior] * len(Section.names)
                    )
                if color_transfer:
                    models = transfer_models.get((root, seed))
                    options.extend(
                        site_color_transfer.transferred(models, before_transfer, im)
                        if models
                        else [before_transfer] * len(site_color_transfer.OUTPUTS)
                    )
                if observe:
                    observe(
                        root,
                        path,
                        seed,
                        dict(zip(names, [mask, *options], strict=True)),
                    )
                for n, m in zip(names, [mask, *options], strict=True):
                    records[seed, n][root.name][group + "/" + path.stem] = [
                        int(truth.sum()),
                        int((truth & m).sum()),
                        int(m.sum()),
                    ]
        print(root.name, "scored", flush=True)
    for (seed, label), data in records.items():
        for name, g, row in audit(data):
            if name == "all" or data[name] != records[seed, "base"][name]:
                print(seed, label, name, g, row, flush=True)

    return records


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs=5, type=Path)
    parser.add_argument("--allow-stationary", action="store_true")
    parser.add_argument("--review", action="store_true")
    parser.add_argument("--color", action="store_true")
    parser.add_argument("--layout", action="store_true")
    parser.add_argument("--erase", action="store_true")
    parser.add_argument("--span", action="store_true")
    parser.add_argument("--cross", action="store_true")
    parser.add_argument("--regional", action="store_true")
    parser.add_argument("--mixture", action="store_true")
    parser.add_argument("--transfer", action="store_true")
    parser.add_argument("--field", action="store_true")
    parser.add_argument("--inset", action="store_true")
    parser.add_argument("--enclosure", action="store_true")
    parser.add_argument("--assortment", action="store_true")
    parser.add_argument("--texture", action="store_true")
    parser.add_argument("--interleaving", action="store_true")
    parser.add_argument("--radial", action="store_true")
    parser.add_argument("--centers", action="store_true")
    parser.add_argument("--material-range", action="store_true")
    parser.add_argument("--fine-support", action="store_true")
    parser.add_argument("--visible-link", action="store_true")
    parser.add_argument("--exterior", action="store_true")
    parser.add_argument("--ring-scale", action="store_true")
    parser.add_argument("--grid-evidence", action="store_true")
    parser.add_argument("--rim-gap", action="store_true")
    parser.add_argument("--directed", action="store_true")
    parser.add_argument("--remainder", action="store_true")
    parser.add_argument("--surplus", action="store_true")
    parser.add_argument("--wave-review", action="store_true")
    parser.add_argument("--strips", action="store_true")
    parser.add_argument("--indent", action="store_true")
    parser.add_argument("--debris", action="store_true")
    parser.add_argument("--chroma-review", action="store_true")
    parser.add_argument("--rods", action="store_true")
    parser.add_argument("--continuity", action="store_true")
    parser.add_argument("--filaments", action="store_true")
    parser.add_argument("--housing", action="store_true")
    parser.add_argument("--attachments", action="store_true")
    parser.add_argument("--slivers", action="store_true")
    parser.add_argument("--imprint", action="store_true")
    parser.add_argument("--blend", action="store_true")
    parser.add_argument("--terminals", action="store_true")
    parser.add_argument("--recenter", action="store_true")
    parser.add_argument("--conflicts", action="store_true")
    parser.add_argument("--pitch", action="store_true")
    parser.add_argument("--bend", action="store_true")
    parser.add_argument("--tinted", action="store_true")
    parser.add_argument("--crease", action="store_true")
    parser.add_argument("--direction", action="store_true")
    parser.add_argument("--scar", action="store_true")
    parser.add_argument("--neighbor", action="store_true")
    parser.add_argument("--omission", action="store_true")
    parser.add_argument("--step", action="store_true")
    parser.add_argument("--shuffle", action="store_true")
    parser.add_argument("--split", action="store_true")
    parser.add_argument("--affinity", action="store_true")
    parser.add_argument("--ownership", action="store_true")
    parser.add_argument("--satellite", action="store_true")
    parser.add_argument("--contact", action="store_true")
    parser.add_argument("--glint", action="store_true")
    parser.add_argument("--cast", action="store_true")
    parser.add_argument("--recess", action="store_true")
    parser.add_argument("--thread", action="store_true")
    parser.add_argument("--strand", action="store_true")
    parser.add_argument("--continuity-score", action="store_true")
    parser.add_argument("--color-pair", action="store_true")
    parser.add_argument("--color-prediction", action="store_true")
    parser.add_argument("--surface-contrast", action="store_true")
    parser.add_argument("--exposure", action="store_true")
    parser.add_argument("--pair-review", action="store_true")
    parser.add_argument("--dark-detail", action="store_true")
    parser.add_argument("--interior", action="store_true")
    parser.add_argument("--curved", action="store_true")
    parser.add_argument("--mixed", action="store_true")
    parser.add_argument("--furrow", action="store_true")
    parser.add_argument("--role-map", action="store_true")
    parser.add_argument("--missing-role", action="store_true")
    parser.add_argument("--displacement", action="store_true")
    parser.add_argument("--motif", action="store_true")
    parser.add_argument("--roughness", action="store_true")
    parser.add_argument("--grain", action="store_true")
    parser.add_argument("--pallor", action="store_true")
    parser.add_argument("--cross-section", action="store_true")
    parser.add_argument("--color-transfer", action="store_true")
    parser.add_argument("--shortfall", action="store_true")
    parser.add_argument("--recheck", action="store_true")
    parser.add_argument("--completion", action="store_true")
    parser.add_argument("--twins", action="store_true")
    args = parser.parse_args()
    run(
        args.roots,
        mobile_only=not args.allow_stationary,
        review=args.review,
        color=args.color,
        layout=args.layout,
        erase=args.erase,
        span=args.span,
        cross=args.cross,
        regional=args.regional,
        mixture=args.mixture,
        transfer=args.transfer,
        field=args.field,
        inset=args.inset,
        enclosure=args.enclosure,
        assortment=args.assortment,
        texture=args.texture,
        interleaving=args.interleaving,
        radial=args.radial,
        centers=args.centers,
        material_range=args.material_range,
        fine_support=args.fine_support,
        visible_link=args.visible_link,
        exterior=args.exterior,
        ring_scale=args.ring_scale,
        grid_evidence=args.grid_evidence,
        rim_gap=args.rim_gap,
        directed=args.directed,
        remainder=args.remainder,
        surplus=args.surplus,
        wave_review=args.wave_review,
        strips=args.strips,
        indent=args.indent,
        debris=args.debris,
        chroma_review=args.chroma_review,
        rods=args.rods,
        continuity=args.continuity,
        filaments=args.filaments,
        housing=args.housing,
        attachments=args.attachments,
        slivers=args.slivers,
        imprint=args.imprint,
        blend=args.blend,
        terminals=args.terminals,
        recenter=args.recenter,
        conflicts=args.conflicts,
        twins=args.twins,
        completion=args.completion,
        recheck=args.recheck,
        shortfall=args.shortfall,
        pitch=args.pitch,
        bend=args.bend,
        tinted=args.tinted,
        crease=args.crease,
        direction=args.direction,
        scar=args.scar,
        neighbor=args.neighbor,
        omission=args.omission,
        step=args.step,
        shuffle=args.shuffle,
        split=args.split,
        affinity=args.affinity,
        ownership=args.ownership,
        satellite=args.satellite,
        contact=args.contact,
        glint=args.glint,
        cast=args.cast,
        recess=args.recess,
        thread=args.thread,
        strand=args.strand,
        continuity_score=args.continuity_score,
        color_pair=args.color_pair,
        color_prediction=args.color_prediction,
        surface_contrast=args.surface_contrast,
        exposure=args.exposure,
        pair_review=args.pair_review,
        dark_detail=args.dark_detail,
        interior=args.interior,
        curved=args.curved,
        mixed=args.mixed,
        furrow=args.furrow,
        role_map=args.role_map,
        missing_role=args.missing_role,
        displacement=args.displacement,
        motif=args.motif,
        roughness=args.roughness,
        grain=args.grain,
        pallor=args.pallor,
        cross_section=args.cross_section,
        color_transfer=args.color_transfer,
    )

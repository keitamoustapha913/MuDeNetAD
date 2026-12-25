"""One experimental inventory detector for stationary and freely moving parts."""

import cv2 as cv
import numpy as np

from .area_landmarks import learn_landmarks
from .landmark_inventory import LandmarkInventory
from .landmark_support import LandmarkSupport
from .mobile_parts import MobileInventory
from .paired_profiles import PairedProfiles


class SharedInventory:
    reflection = color_evidence = boundary = None
    excess = wave = transplant = sector = periodic = attachment_end = None
    surface = link_surface = mobile_material = component_damage = None
    neural_surface = True
    edge_repair = surplus_views = None
    gap_surfaces = ()
    learn_material_field = False
    material_field = None
    learn_material_extent = False
    material_extents = ()
    contact_occupancy = None
    learn_contact_occupancy = False
    learn_contact_track = False
    vacancy = None
    learn_vacancy = False
    learn_pixel_owner = False
    rank_material = False
    learn_region_texture = False
    region_textures = ()
    patch_break = None
    patch_deformation = None
    learn_deformation = False
    learn_outline = False
    outline_limit = None
    learn_free_space = False
    learn_region_evidence = False
    region_evidence = None
    cross_fit_links = False
    check_attachments = False
    learn_continuation = False
    continuation_report = None
    rank_frames = False
    learn_rings = False
    rings = ()
    learn_stripes = False
    stripes = ()
    check_spare = False
    spare_component = None
    complete_ends = False
    learn_rims = False
    rims = ()
    learn_displacement = False
    profile_interface = False
    learn_interface = False
    interfaces = ()
    learn_contrast_surface = False
    contrast_surface = ()
    learn_bands = False
    bands = ()
    learn_film = False
    recover_film = False
    film = ()
    learn_mixtures = False
    mixtures = ()
    learn_zone_counts = False
    zone_counts = None
    learn_traces = False
    traces = ()
    learn_tails = False
    tails = ()
    learn_registered_color = False
    registered_color = None
    learn_sections = False
    sections = None
    learn_direction = False
    direction = None
    learn_joins = False
    respect_surplus = False
    learn_conflict_pixels = False
    conflict_pixels = None
    predict_views = False
    view_prediction = None
    predict_layout = False
    layout_prediction = None
    free_space = None
    direct_free_space = False
    recover_pair = False
    aligned_types = False
    aligned_surplus = False
    positive_pairs_only = False
    surface_recheck = True
    isolated_texture = False
    check_local_evidence = False
    local_evidence = None
    completion_check = zone_reach = None
    zone_boundary = zone_chip = zone_direction = zone_attachment = None
    stationary = zone_identity = zone_extent = zone_break = None
    zone_surface = zone_completion = zone_context = zone_refinement = None
    zone_silhouette = zone_contrast = zone_extension = zone_fragment = None

    def __init__(self, train, seed, *, components=False, patch_search=False):
        self.patch_search = patch_search
        self.components = components
        self.variant = self.joint = self.surface = None
        self.model = learn_landmarks(train, seed, refine=True)
        if self.model is None:
            raise ValueError("No recurring landmarks in normal photographs")
        self.train = train
        self.seed = seed

    def calibrate(self, validation):
        if self.components:
            from .edge_repair import EdgeRepair

            self.edge_repair = EdgeRepair.learn(self.train, validation, self.seed)
        if self.predict_layout:
            from .layout_prediction import choose_layout

            self.layout_prediction = choose_layout(
                self.model, self.train, validation, self.seed
            )
            self.inventory = LandmarkInventory.learn(
                self.model, validation, fixed=self.layout_prediction["fixed"]
            )
        else:
            self.inventory = LandmarkInventory.learn(self.model, validation)
        if self.inventory is None:
            raise ValueError("No stable separation between objects and distractors")
        self.support = self.mobile = None
        if self.inventory.fixed:
            self.support = LandmarkSupport.learn(self.inventory, self.train, self.seed)
        else:
            self.mobile = MobileInventory.learn(
                self.inventory,
                self.train,
                validation,
                self.seed,
                checked=True,
                patch_search=self.patch_search,
                aligned_surplus=self.aligned_surplus,
            )
            if self.mobile is not None:
                self.mobile.shortage_consensus = self.components
                if self.components and not self.aligned_surplus:
                    from .type_completion import TypeCompletion

                    if self.aligned_types:
                        from .aligned_types import AlignedTypes

                        self.mobile.aligned_types = True
                        completion = AlignedTypes
                    else:
                        completion = TypeCompletion
                    self.mobile.completion = completion.learn(
                        self.mobile, self.train, validation, self.seed
                    )
        if self.components and self.inventory.fixed and self.support is None:
            from .landmark_motion import learn_variant_detector

            route = None
            if self.predict_views:
                from .context_views import choose_views

                self.view_prediction = choose_views(
                    self.inventory, self.train, validation, self.seed,
                    cross_fit=self.cross_fit_links,
                )
                route = self.view_prediction["route"]
            if route in (None, "landmark_motion"):
                self.variant = learn_variant_detector(
                    self.inventory, self.train, self.seed, rank_frames=self.rank_frames
                )
            if self.variant is not None:
                self.variant.calibrate(validation)
                if self.learn_conflict_pixels and self.view_prediction is not None:
                    from .conflict_pixels import ConflictPixels

                    self.conflict_pixels = ConflictPixels.learn(
                        self.inventory,
                        self.train,
                        validation,
                        self.view_prediction,
                        self.seed,
                    )
                if self.learn_region_evidence:
                    from .region_evidence import RegionEvidence

                    self.region_evidence = RegionEvidence.learn(
                        self.variant, self.train, validation, self.seed
                    )
                self.boxes = [a.box for a in self.variant.atlases]
                self.method = "landmark_motion"
                self.pair = None
                del self.train
                return
            from .landmark_pair import LandmarkPair

            if route in (None, "joint"):
                self.joint = LandmarkPair.learn(
                    self.inventory, self.train, validation, self.seed
                )
            if self.joint is None:
                from .variable_regions import regions

                parts = regions(self.train, self.inventory, self.seed)
                if parts is not None:
                    from .materials import Materials

                    self.variant = Materials.learn(
                        self.train, self.seed, learn_regions=True, regions=parts
                    )
                    self.variant.calibrate(
                        validation,
                        learn_interface=self.learn_interface,
                        profile_train=self.train if self.profile_interface or self.learn_displacement else None,
                        learn_displacement=self.learn_displacement,
                        seed=self.seed,
                    )
                    self.interfaces = tuple(self.variant.interfaces.values())
                    self.boxes = self.variant.boxes
                    from .gap_surface import GapSurface

                    gaps = []
                    for item in self.variant.nested:
                        if item is None:
                            continue
                        model = GapSurface.learn(
                            self.train, item.part, item.level, self.seed
                        )
                        if model is not None:
                            model.calibrate(validation)
                            gaps.append(model)
                    self.gap_surfaces = tuple(gaps)
                    if self.learn_rings:
                        from .ring_color import RingSurface

                        self.rings = tuple(
                            RingSurface.learn(item, self.train, validation, self.seed)
                            for item in self.variant.nested if item is not None
                        )
                    if self.learn_stripes:
                        from .stripe_color import StripeSurface

                        self.stripes = tuple(
                            StripeSurface.learn(item, self.train, validation, self.seed)
                            for item in self.variant.nested if item is not None
                        )
                    if self.learn_rims:
                        from .rim import RimSurface

                        self.rims = tuple(
                            RimSurface.learn(item, self.train, validation, self.seed)
                            for item in self.variant.nested if item is not None
                        )
                    if self.learn_bands:
                        from .film_context import SurfaceBand

                        self.bands = tuple(
                            model
                            for item in self.variant.nested
                            if item is not None
                            and (model := SurfaceBand.learn(
                                item, self.train, validation, self.seed
                            )) is not None
                        )
                    if self.learn_film:
                        from .film import Film

                        self.film = tuple(
                            model
                            for item in self.variant.nested
                            if item is not None
                            and (model := Film.learn(item, self.train, validation, self.seed)) is not None
                        )
                        if self.recover_film:
                            from .film_recovery import Foreground

                            for model in self.film:
                                model.foreground = Foreground.learn(
                                    model.inventory, self.train, self.seed
                                )
                    if self.learn_contrast_surface:
                        from .contrast_surface import ContrastSurface

                        self.contrast_surface = tuple(
                            ContrastSurface.learn(item, self.train, validation, self.seed)
                            for item in self.variant.nested if item is not None
                        )
                    if self.learn_mixtures:
                        from .mixture import Mixture

                        self.mixtures = tuple(
                            model
                            for group in self.variant.groups if len(group) > 1
                            for mask in group
                            if (model := Mixture.learn(self.train, validation, mask, self.seed))
                            is not None
                        )
                    if self.learn_traces:
                        from .material_trace import MaterialTrace

                        self.traces = tuple(
                            model
                            for group in self.variant.groups if len(group) > 1
                            for mask in group
                            if (model := MaterialTrace.learn(self.train, validation, mask, self.seed))
                            is not None
                        )
                    if self.learn_tails:
                        from .material_tail import MaterialTail

                        self.tails = tuple(
                            model
                            for group in self.variant.groups if len(group) > 1
                            for mask in group
                            if (model := MaterialTail.learn(self.train, validation, mask))
                            is not None
                        )
                    if self.learn_material_extent:
                        from .material_extent import MaterialExtent

                        x, y = self.inventory.centers.astype(int).T
                        extents = []
                        textures = []
                        for part in parts:
                            if part[y, x].any():
                                continue
                            other = np.logical_or.reduce(parts) & ~part
                            extent = MaterialExtent.learn(
                                self.train, validation, part, other, self.seed
                            )
                            if extent is not None:
                                extents.append(extent)
                                if self.learn_region_texture:
                                    from .region_texture import RegionTexture

                                    texture = RegionTexture.learn(
                                        self.train, validation, other, part, self.seed
                                    )
                                    if texture is not None:
                                        textures.append(texture)
                        self.region_textures = tuple(textures)
                        self.material_extents = tuple(extents)
                    if self.learn_material_field:
                        from .material_field import MaterialField

                        x, y = self.inventory.centers.astype(int).T
                        mixed = [part for part in parts if not part[y, x].any()]
                        self.material_field = MaterialField.learn(
                            self.train, validation, mixed
                        )
                    if self.learn_vacancy:
                        from .vacancy import Vacancy

                        def peaks(images):
                            return np.stack(
                                [
                                    np.column_stack(self.model.locate(im))
                                    for im in images
                                ]
                            )

                        self.vacancy = Vacancy.learn(
                            self.train,
                            validation,
                            peaks(self.train),
                            peaks(validation),
                            getattr(self.model, "radius", 3),
                            self.seed,
                            learn_owner=self.learn_pixel_owner,
                        )
                    self.method = "variable_regions"
                    self.pair = None
                    del self.train
                    return
        if self.joint is not None:
            from .component_damage import ComponentDamage
            from .link_surface import learn

            if self.learn_joins:
                from .join import JoinDetector

                def spans(images):
                    return [
                        self.joint.observe(*self.joint.locate(im)).middle > 0
                        for im in images
                    ]

                self.joint.join = JoinDetector.learn(
                    spans(self.train), spans(validation), self.joint.density, self.seed
                )
            if self.learn_contact_occupancy:
                from .contact_occupancy import ContactOccupancy

                self.contact_occupancy = ContactOccupancy.learn(
                    self.joint,
                    self.train,
                    validation,
                    self.seed,
                    track=self.learn_contact_track,
                )
            self.link_surface = learn(self.joint, self.train, validation, self.seed)
            if self.learn_sections:
                from .cross_section import SectionDamage

                self.sections = SectionDamage.learn(
                    self.joint, self.train, validation, self.seed
                )
            if self.learn_registered_color:
                from .registered_color import RegisteredColor

                self.registered_color = RegisteredColor.learn(
                    self.joint.endpoints, self.train, validation, self.seed
                )
            self.component_damage = ComponentDamage.learn(
                self.joint.endpoints, self.train, validation, self.seed
            )
        self.pair = (
            PairedProfiles.learn(self.inventory, self.train, validation, self.seed)
            if self.mobile is not None
            else None
        )
        if self.components and self.mobile is not None:
            from .mobile_surface import MobileSurface

            self.surface = MobileSurface.learn(
                self.mobile, self.train, validation, self.seed, self.inventory.radius
            )
            if self.surface is not None:
                self.surface.check_scale_views = self.patch_search
                if self.check_local_evidence and self.mobile.completion is not None:
                    from .local_evidence import LocalEvidence

                    self.local_evidence = LocalEvidence.learn(self.surface, self.train)
                self.surface.recheck_boundary = (
                    self.patch_search and self.surface_recheck
                )
                if (
                    self.patch_search
                    and self.surface_recheck
                    and self.surface.finish is not None
                ):
                    finish = self.surface.finish
                    self.surface.local_finish_limit = max(
                        finish.limit, max(finish.score(im)[0] for im in self.train)
                    )
        if self.components and self.pair is not None:
            from .paired_extent import PairedExtent

            self.pair.extent = PairedExtent.learn(
                self.inventory, self.pair.box, self.train, validation, self.seed
            )
            if self.learn_continuation and self.pair.extent is not None:
                from .continuation import learn

                self.pair.extent.continuation, self.continuation_report = learn(
                    self.pair, self.train, validation, self.seed
                )
            if self.learn_direction:
                from .paired_direction import PairedDirection

                self.direction = PairedDirection.learn(
                    self.pair, self.train, validation, self.seed
                )
            if self.pair.extent is not None:
                from .paired_reflection import PairedReflection

                self.reflection = PairedReflection.learn(
                    self.inventory, self.pair.extent, self.train, validation, self.seed
                )
            if (
                self.pair.extent is not None
                and self.surface is not None
                and self.surface.texture is not None
            ):
                from .attachment_end import AttachmentEnd

                self.attachment_end = AttachmentEnd.learn(
                    self.inventory, self.surface.texture.net, validation
                )
        if self.mobile is not None:
            self.boxes = [cv.boundingRect(np.uint8(self.mobile.region))]
            self.method = "mobile"
            if self.check_spare:
                from .spare_component import SpareComponent

                self.spare_component = SpareComponent.learn(
                    self.mobile, self.train, validation
                )
            if self.learn_free_space:
                from .free_space import FreeSpace

                self.free_space = FreeSpace.learn(self.train, self.mobile, self.seed)
                if self.learn_outline and self.free_space is not None:
                    self.outline_limit = self.free_space.background_limit(validation)
            if self.components and self.surface is not None and self.neural_surface:
                from .mobile_boundary import MobileBoundary
                from .mobile_excess import MobileExcess
                from .mobile_sector import MobileSector
                from .mobile_transplant import MobileTransplant
                from .mobile_wave import MobileWave
                from .surplus_views import SurplusViews

                self.surplus_views = SurplusViews.learn(
                    self.inventory, self.train, validation, self.seed
                )

                self.boundary = MobileBoundary.learn(self.train, self.seed)
                if not self.aligned_surplus:
                    self.excess = MobileExcess.learn(
                        self.mobile, self.train, validation
                    )
                self.sector = MobileSector.learn(
                    self.mobile, self.train, validation, self.seed
                )
                self.transplant = MobileTransplant.learn(
                    self.train, validation, self.boxes[0], self.mobile.radius, self.seed
                )
                self.wave = MobileWave.learn(
                    self.train, validation, self.boxes[0], self.mobile.radius, self.seed
                )
                if (
                    self.patch_search
                    and self.isolated_texture
                    and self.wave is not None
                ):
                    self.wave.calibrate_free(self.mobile, self.train, validation)
            if self.attachment_end is not None:
                from .periodic_attachment import PeriodicAttachment

                self.periodic = PeriodicAttachment.learn(
                    self.train,
                    validation,
                    self.inventory,
                    self.pair.extent,
                    self.attachment_end,
                    self.boxes[0],
                    self.seed,
                    invert=self.patch_search and not self.positive_pairs_only,
                )
        elif self.support is not None:
            self.boxes = [
                cv.boundingRect(np.uint8(self.support.zones == idx + 1))
                for idx in range(self.model.count)
            ]
            self.method = "support"
            if self.learn_zone_counts:
                from .zone_count import ZoneEnsemble

                self.zone_counts = ZoneEnsemble.learn(self.support, self.train, self.seed)
            if self.components:
                from .completion_check import CompletionCheck
                from .stationary import Stationary
                from .zone_boundary import ZoneBoundary
                from .zone_break import ZoneBreak
                from .zone_chip import ZoneChip
                from .zone_completion import ZoneCompletion
                from .zone_context import ZoneContext
                from .zone_contrast import ZoneContrast
                from .zone_direction import ZoneDirection
                from .zone_extension import ZoneExtension
                from .zone_extent import ZoneExtent
                from .zone_fragment import ZoneFragment
                from .zone_identity import ZoneIdentity
                from .zone_reach import ZoneReach
                from .zone_refinement import ZoneRefinement
                from .zone_silhouette import ZoneSilhouette
                from .zone_surface import ZoneSurface

                self.zone_completion = ZoneCompletion.learn(
                    self.train, validation, self.support, self.boxes
                )

                if self.zone_completion is not None:
                    self.zone_contrast = ZoneContrast.learn(self.train, self.boxes)
                    if self.zone_contrast is not None:
                        self.zone_fragment = ZoneFragment.learn(
                            self.zone_contrast, self.train, validation, self.seed
                        )
                        if self.zone_fragment is not None:
                            self.zone_break = ZoneBreak.learn(
                                self.zone_contrast, self.train, self.seed
                            )
                        self.zone_extension = ZoneExtension.learn(
                            self.zone_contrast, self.train, validation, self.seed
                        )
                        self.zone_direction = ZoneDirection.learn(
                            self.zone_extension, self.train, validation, self.seed
                        )
                        self.zone_reach = ZoneReach.learn(
                            self.zone_direction, validation
                        )
                self.zone_surface = ZoneSurface.learn(
                    self.train, validation, self.boxes, self.seed
                )
                self.zone_context = ZoneContext.learn(
                    self.train, validation, self.boxes, self.seed
                )
                self.zone_silhouette = ZoneSilhouette.learn(
                    self.train, validation, self.boxes, self.seed
                )
                if self.zone_surface is not None:
                    self.zone_refinement = ZoneRefinement.learn(
                        self.train, self.boxes, self.seed, validation
                    )
                self.stationary = Stationary.learn(self.train, validation, self.seed)
                self.zone_identity = ZoneIdentity.learn(
                    self.train, self.boxes, self.seed
                )
                self.zone_extent = ZoneExtent.learn(self.train, self.boxes, self.seed)
                if self.zone_extent is not None:
                    from .zone_attachment import ZoneAttachment

                    self.zone_attachment = ZoneAttachment.learn(
                        self.train, validation, self.zone_extent, self.seed
                    )
                self.completion_check = CompletionCheck.learn(
                    self.zone_contrast, validation
                )
                self.zone_boundary = ZoneBoundary.learn(self.zone_contrast, self.train)
                self.zone_chip = ZoneChip.learn(
                    self.zone_contrast, self.train, validation, self.seed,
                    complete_ends=self.complete_ends,
                )
        elif self.inventory.fixed:
            r = round(self.inventory.radius)
            self.boxes = [
                (round(x) - r, round(y) - r, 2 * r, 2 * r)
                for x, y in self.inventory.centers
            ]
            self.method = "joint" if self.joint is not None else "landmarks"
        else:
            self.boxes = []
            self.method = "abstain"
        if self.components and (self.mobile is not None or self.support is not None):
            from .color_evidence import ColorEvidence

            self.color_evidence = ColorEvidence.learn(self.train, self.boxes, self.seed)
        if self.components and self.mobile is not None and self.surface is not None:
            from .mobile_material import fit

            self.mobile_material = fit(self.train, self.seed)
            if self.patch_search:
                from .patch_break import PatchBreak

                samples = (
                    self.train,
                    np.stack([self.mobile.locate(im) for im in self.train]),
                    validation,
                    np.stack([self.mobile.locate(im) for im in validation]),
                    self.seed,
                )
                self.patch_break = PatchBreak.train(*samples)
                if self.learn_deformation:
                    from .patch_deformation import learn

                    self.patch_deformation = PatchBreak.train(*samples, learner=learn)
        del self.train

    def break_result(self, image, mask, event):
        if self.zone_break is not None:
            mask = self.zone_break.refine(image, mask)
        if self.zone_boundary is not None:
            mask = self.zone_boundary.refine(image, mask)
        return mask.astype("f") * 0.95, [event]

    def extent_score(self, image, extent, mask, event):
        if not self.rank_material:
            return mask.astype("f") * 0.95
        response = extent.field(image)
        if event == "material_spill":
            evidence = response * extent.other
        else:
            evidence = (1 - response) * extent.support
        return rank_refinement(mask, evidence)

    def predict(self, image, relations=True):
        if relations:
            for extent in self.material_extents:
                change = extent.predict(image)
                if change is not None:
                    mask, event = change
                    return self.extent_score(image, extent, mask, event), [event]
        if self.neural_surface:
            for surface in self.bands:
                damaged = surface.predict(image)
                if damaged is not None:
                    return damaged.astype("f") * 0.95, ["surface_band"]
            for surface in self.film:
                damaged = surface.predict(image)
                if damaged is not None:
                    return damaged.astype("f") * 0.95, ["surface_film"]
        result = self.primary(image, relations)
        if (
            relations
            and self.direction is not None
            and self.pair is not None
            and self.pair.extent is not None
        ):
            mask = self.direction.repair(image, self.pair, result[1])
            if mask is not None:
                return mask.astype("f") * 0.95, ["paired_direction"]
        if relations and result[1] == ["underfilled"] and self.vacancy is not None:
            row = np.column_stack(self.model.locate(image))
            refined = self.vacancy.refine(image, row, result[0])
            if refined is not None:
                return refined, ["vacancy"]
        if relations and result[1] == ["misplaced_material"] and self.region_textures:
            from localization_metrics import BIN

            original = np.rint(result[0] * 255) >= BIN
            for texture in self.region_textures:
                mask = texture.predict(image)
                if mask is not None and (original & mask).any():
                    if self.rank_material:
                        return rank_refinement(mask, result[0]), ["region_texture"]
                    return mask.astype("f") * 0.95, ["region_texture"]
        if (
            self.local_evidence is not None
            and relations
            and self.neural_surface
            and result[1] == ["local_damage"]
        ):
            from .local_evidence import observation

            if self.local_evidence.explains(observation(self.surface, image)):
                return self.deformation_result(image, (np.zeros_like(result[0]), []))
        if (
            self.recover_pair
            and relations
            and self.neural_surface
            and result[1] == ["unexplained_detail"]
            and self.pair is not None
            and self.pair.extent is not None
            and self.pair.extent.explains_detail(image, self.inventory, result[0] > 0)
        ):
            return np.zeros_like(result[0]), []
        if (
            self.region_evidence is None
            and self.edge_repair is None
            and not self.gap_surfaces
            and self.material_field is None
            and not self.material_extents
            and self.patch_break is None
            and not self.check_attachments
            and not self.rings
            and not self.stripes
            and not self.rims
            and not self.contrast_surface
            and not self.mixtures
            and not self.traces
            and not self.tails
            and self.registered_color is None
            and self.sections is None
            and self.spare_component is None
            and self.patch_deformation is None
        ):
            return result
        from localization_metrics import BIN

        score, events = result
        if events or np.any(np.rint(score * 255) >= BIN):
            return result
        if self.edge_repair is not None:
            repair = self.edge_repair.predict(image)
            if repair is not None:
                return repair, ["edge_repair"]
        if self.region_evidence is not None and self.neural_surface:
            region = self.region_evidence.predict(self.variant, image)
            if region is not None:
                return region.astype("f") * 0.95, ["region_evidence"]
        for gap in self.gap_surfaces:
            repair = gap.predict(image)
            if repair is not None:
                return repair, ["gap_surface"]
        if relations:
            for extent in self.material_extents:
                change = extent.detail(image)
                if change is not None:
                    mask, event = change
                    return self.extent_score(image, extent, mask, event), [event]
        if self.material_field is not None and self.neural_surface:
            mask = self.material_field.predict(image, seed=self.seed)
            if mask is not None:
                return mask.astype("f") * 0.95, ["material_field"]
        if self.patch_break is not None and self.neural_surface:
            missing = self.patch_break.predict(image, self.mobile.locate(image))
            if missing is not None:
                return missing.astype("f") * 0.95, ["patch_break"]
        if relations and self.neural_surface:
            if self.check_attachments and self.joint is not None:
                conflict = self.joint.attachment_conflict(image)
                if conflict is not None:
                    return conflict.astype("f") * 0.95, ["attachment_conflict"]
            for mixture in self.mixtures:
                area = mixture.predict(image)
                if area is not None:
                    return area * 0.92, ["material_substitution"]
        if self.neural_surface:
            for surface in self.rings:
                damaged = surface.predict(image)
                if damaged is not None:
                    return damaged.astype("f") * 0.95, ["ring_color"]
            for surface in self.stripes:
                damaged = surface.predict(image)
                if damaged is not None:
                    return damaged.astype("f") * 0.95, ["stripe_color"]
        if self.sections is not None and self.neural_surface:
            damage = self.sections.predict(self.joint, image)
            if damage is not None:
                mask, event = damage
                return mask.astype("f") * 0.95, [event]
        if self.registered_color is not None and self.neural_surface:
            damage = self.registered_color.predict(image)
            if damage is not None:
                return damage.astype("f") * 0.95, ["registered_color"]
        if self.neural_surface:
            for tail in self.tails:
                mask = tail.predict(image)
                if mask is not None:
                    return mask.astype("f") * 0.95, ["material_tail"]
            for surface in self.rims:
                damaged = surface.predict(image)
                if damaged is not None:
                    return damaged.astype("f") * 0.95, ["rim_color"]
            for surface in self.contrast_surface:
                damaged = surface.predict(image)
                if damaged is not None:
                    return damaged.astype("f") * 0.95, ["surface_contrast"]
            for trace in self.traces:
                damaged = trace.predict(image)
                if damaged is not None:
                    return damaged.astype("f") * 0.95, ["material_trace"]
        result = self.deformation_result(image, result)
        if self.spare_component is not None and self.neural_surface and not result[1]:
            extra = self.spare_component.predict(image, self.mobile.locate(image))
            if extra is not None:
                return extra.astype("f") * 0.95, ["spare_component"]
        return result

    def deformation_result(self, image, result):
        if self.patch_deformation is not None and self.neural_surface:
            bent = self.patch_deformation.predict(image, self.mobile.locate(image))
            if bent is not None:
                return bent.astype("f") * 0.95, ["patch_deformation"]
        return result

    def primary(self, image, relations=True):
        if getattr(self, "variant", None) is not None:
            result = self.variant.predict(image, relations=relations)
            if self.conflict_pixels is not None and any(
                event.startswith("conflict_") for event in result[1]
            ):
                from localization_metrics import BIN

                points = self.model.locate(image)[0][: self.model.count]
                original = np.rint(result[0] * 255) >= BIN
                region = self.conflict_pixels.predict(image, points, original)
                if region is not None:
                    # Keep existing confidence ranks. Additional support enters
                    # at the decision boundary, below the original strong scores.
                    return np.maximum(result[0], region.astype("f") * (BIN / 255)), [
                        "view_conflict"
                    ]
            return result
        if (
            not relations
            and self.surface is None
            and self.zone_surface is None
            and self.zone_completion is None
        ):
            return np.zeros(image.shape[:2], "f"), []
        surplus_mask = None
        if self.mobile is not None:
            if relations and self.surplus_views is not None:
                surplus = self.surplus_views.predict(image)
                if surplus is not None:
                    return surplus.astype("f") * 0.95, ["surplus_views"]
            mask, event = (
                self.mobile.predict(image)
                if relations
                else (np.zeros(image.shape[:2], bool), "none")
            )
            if self.surface is not None:
                result = self.surface.predict(image, event, neural=self.neural_surface)
                if result is not None:
                    mask, event = result
            if (
                self.sector is not None
                and self.neural_surface
                and event in ("none", "unexplained_detail")
            ):
                sector = self.sector.predict(image, self.mobile.locate(image)[:-1])
                if sector is not None:
                    mask, event = sector, "missing_sector"
            if relations and event == "none" and self.pair is not None:
                conflict = self.pair.predict(image)
                if conflict is not None:
                    mask, event = conflict, "paired_appearance"
            if (
                event == "none"
                and self.attachment_end is not None
                and self.neural_surface
                and self.surface.texture is not None
            ):
                points, scores = self.inventory.model.locate(image)
                if scores[0] >= self.inventory.threshold > scores[1]:
                    missing = self.attachment_end.predict(
                        image, self.surface.texture.net, points, self.inventory.radius
                    )
                    if missing is not None:
                        mask, event = missing, "attachment_end"
            if (
                event == "none"
                and self.periodic is not None
                and self.neural_surface
                and self.surface.texture is not None
            ):
                candidate = self.periodic.predict(image, self.surface.texture.net)
                if candidate is not None:
                    mask, event = candidate, "periodic_attachment"
            if event == "none" and self.transplant is not None and self.neural_surface:
                inserted = self.transplant.predict(image)
                if inserted is not None:
                    mask, event = inserted, "transplanted_texture"
            if event == "none" and self.wave is not None and self.neural_surface:
                faint = self.wave.predict(image)
                if faint is not None:
                    mask, event = faint, "periodic_texture"
            if event == "none" and self.reflection is not None and self.neural_surface:
                worn = self.reflection.predict(image)
                if worn is not None:
                    mask, event = worn, "paired_reflection"
            if (
                event == "boundary"
                and self.boundary is not None
                and self.neural_surface
            ):
                mask = self.boundary.refine(image, mask)
            if event == "extra" and self.excess is not None and self.neural_surface:
                surplus = self.excess.predict(image, self.mobile.locate(image))
                if surplus is not None:
                    mask, event = surplus
            if self.mobile_material is not None and self.neural_surface:
                from .mobile_material import verify

                mask, event = verify(self.mobile_material, image, mask, event)
            if self.outline_limit is not None and event in (
                "unexplained_detail",
                "enlarged_component",
            ):
                mask = self.free_space.refine_outline(image, mask, self.outline_limit)
            if self.free_space is not None and event in (
                "missing",
                "missing_other",
                "type_shortage",
            ):
                mask = self.free_space.predict(
                    image, None if self.direct_free_space else self.mobile
                )
            events = [] if event == "none" else [event]
        elif self.support is not None:
            mask, events = np.zeros(image.shape[:2], bool), []
            if relations:
                if self.zone_counts is None:
                    mask, missing, extra = self.support.predict(image)
                else:
                    mask, missing, extra = self.zone_counts.predict(self.support, image)
                events = ["missing"] * missing + ["extra"] * extra
                if self.respect_surplus and events == ["extra"]:
                    surplus_mask = mask.copy()
            if self.zone_completion is not None and events in ([], ["missing"]):
                fragment = self.zone_completion.predict(image)
                if fragment is not None:
                    mask, events = fragment, ["zone_completion"]
                    if self.zone_fragment is not None:
                        restored = self.zone_fragment.predict(image)
                        if restored is not None:
                            return self.break_result(image, restored, "zone_fragment")
                    if self.zone_contrast is not None:
                        index = self.support.observe(image)[1].argmin()
                        aligned = self.zone_contrast.predict(image, index)
                        if aligned is not None:
                            return self.break_result(image, aligned, "zone_contrast")
            if (
                self.zone_surface is not None
                and len(events) <= 1
                and events != ["zone_completion"]
            ):
                damage = self.zone_surface.predict(image)
                if damage is not None:
                    mask, events = damage, ["zone_damage"]
            if self.zone_context is not None and events in ([], ["extra"]):
                detail = self.zone_context.refine(image, mask, self.support)
                if detail is not None:
                    mask, events = detail, ["zone_detail"]
            if self.zone_refinement is not None and events in (
                ["zone_damage"],
                ["zone_detail"],
            ):
                mask = self.zone_refinement.refine(image, mask)
            if self.zone_identity is not None and events and set(events) == {"extra"}:
                mask, inserted = self.zone_identity.refine(
                    image, mask, single=len(events) == 1
                )
                if inserted:
                    events = ["zone_identity"]
            if self.zone_fragment is not None and not events:
                restored = self.zone_fragment.predict(image)
                if restored is not None:
                    return self.break_result(image, restored, "zone_fragment")
            if self.zone_extension is not None and events in ([], ["zone_completion"]):
                extension = self.zone_extension.predict(image)
                if extension is not None:
                    return extension.astype("f") * 0.95, ["zone_extension"]
            if self.zone_silhouette is not None and events in ([], ["zone_completion"]):
                gap = self.zone_silhouette.predict(image)
                if gap is not None:
                    mask, events = gap, ["zone_silhouette"]
            if (
                not events
                and self.zone_refinement is not None
                and self.zone_refinement.mark is not None
            ):
                stain = self.zone_refinement.mark.predict(image)
                if stain is not None:
                    mask, events = stain, ["zone_mark"]
            if self.zone_extent is not None and events in (
                ["zone_damage"],
                ["zone_mark"],
                ["zone_detail"],
            ):
                mask = self.zone_extent.refine(image, mask)
                if self.zone_attachment is not None:
                    mask = self.zone_attachment.refine(image, mask)
            if relations and not events and self.stationary is not None:
                missing_structure = self.stationary.predict(image)
                if missing_structure is not None:
                    mask, events = missing_structure, ["missing_structure"]
            if self.zone_direction is not None:
                mask, events = self.zone_direction.refine(image, mask, events)
            if not events and self.zone_chip is not None:
                chip = self.zone_chip.predict(image)
                if chip is not None:
                    mask, events = chip, ["zone_chip"]
            if events == ["zone_completion"] and self.completion_check is not None:
                mask, events = self.completion_check.resolve(
                    image, mask, self.zone_surface
                )
            if not events and self.zone_reach is not None:
                recovered = self.zone_reach.predict(image)
                if recovered is not None:
                    mask, events = recovered, ["zone_reach"]
        else:
            result = self.joint.predict(image) if self.joint is not None else None
            if result is not None:
                mask, event = result
                events = [event] if event else []
            else:
                mask, _ = self.inventory.predict(image)
                events = ["position_or_count"] if mask.any() else []
            if events == ["position_or_count"] and self.joint is not None:
                from .partner_completion import recover

                restored = recover(self.joint.layout, self.joint.endpoints, image)
                if restored is not None:
                    mask, events = restored, ["missing_partner"]
            if not events and self.link_surface is not None:
                from .link_surface import predict

                damage = predict(self.joint, self.link_surface, image)
                if damage is not None:
                    mask, events = damage, ["link_surface"]
            if (
                not events
                and self.component_damage is not None
                and self.joint.endpoints is not None
            ):
                damage = self.component_damage.predict(self.joint.endpoints, image)
                if damage is not None:
                    mask, events = damage, ["component_damage"]
            if not events and self.contact_occupancy is not None and relations:
                missing = self.contact_occupancy.predict(self.joint, image)
                if missing is not None:
                    return missing.astype("f") * 0.95, ["contact_occupancy"]
        if self.color_evidence is not None and self.neural_surface:
            mask = self.color_evidence.refine(image, mask, events)
        if surplus_mask is not None and events == ["zone_damage"]:
            mask, events = resolve_surplus(
                image, surplus_mask, mask, self.zone_identity
            )
        return mask.astype("f") * 0.95, events


def resolve_surplus(image, surplus, damage, identity):
    """A local surface prediction can explain extra material only where they overlap."""
    if (surplus & damage).any() or not surplus.any():
        return damage, ["zone_damage"]
    if identity is not None:
        surplus, inserted = identity.refine(image, surplus, single=True)
        if inserted:
            return surplus, ["zone_identity"]
    return surplus, ["extra"]


def rank_refinement(mask, evidence):
    """Preserve the refined decision and order each side by network evidence."""
    from localization_metrics import BIN

    evidence = np.clip(evidence, 0, 1)
    return (
        np.where(mask, BIN + (255 - BIN) * evidence, (BIN - 1) * evidence).astype("f")
        / 255
    )

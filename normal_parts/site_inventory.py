"""Discover stationary sites, freely moving parts or recurring materials."""

from dataclasses import dataclass

import numpy as np

from . import site_occlusion
from .local_depth import LocalDepth, depth, near_core, typical_peak
from .masked_outline import OutlineInspector
from .site_accessible_area import AccessibleArea
from .site_aligned_support import AlignedSupport
from .site_aperture import Aperture
from .site_arc_gap import ArcGap
from .site_arc_review import review as review_arc
from .site_arc_search import ArcSearch
from .site_arc_texture import ArcTexture
from .site_axis_damage import AxisDamage
from .site_axis_fragment import Fragment
from .site_bare_ends import BareEnds
from .site_border_link import BorderLink
from .site_break import BreakCheck
from .site_chroma_field import ChromaField
from .site_color_choice import ColorChoice
from .site_color_density import UnseenColor
from .site_color_extent import ColorExtent
from .site_color_reach import ColorReach
from .site_compact_core import Interior
from .site_cut_extent import CutExtent
from .site_dark_fraction import DarkFraction
from .site_deficit_review import review as review_deficit
from .site_depletion import Depletion
from .site_dim_span import DimSpan
from .site_expansion import Expansion
from .site_extra_shape import ExtraShape
from .site_faint_opening import FaintOpening
from .site_fine_change import FineChange
from .site_inventory_edges import InventoryEdges
from .site_link_cells import LinkCells
from .site_link_edit import SupportPrediction
from .site_mass_geometry import weights
from .site_material_codes import MaterialCodes
from .site_material_reconstruction import MaterialReconstruction
from .site_mix_range import MixRange
from .site_mobile_material import MobileInventory
from .site_motion_inventory import MotionInventory
from .site_moving_surface import MovingSurface
from .site_opening_review import OpeningReview
from .site_oriented_mark import OrientedMark
from .site_origin import Origin
from .site_overlay import Overlay
from .site_paired_boundary import PairedBoundary
from .site_part_detail import PartDetail
from .site_partial_component import PartialComponent
from .site_partner import Partner
from .site_patch_memory import PatchMemory
from .site_radial_cut import RadialCut
from .site_radial_scale import RadialScale
from .site_ragged_edge import RaggedEdge
from .site_recolored import Recolored
from .site_redirect import review as redirect_review
from .site_region_contrast import RegionContrast
from .site_region_exchange import Exchange, spread_warning
from .site_region_inventory import RegionInventory
from .site_region_local import LocalPatches
from .site_region_occupancy import Occupancy
from .site_region_patterns import Patterns
from .site_relief import Relief
from .site_rim_color import RimColor
from .site_scuff import Scuff
from .site_shine import Shine
from .site_short_extra import ShortExtra
from .site_smooth_span import SmoothSpan
from .site_socket_fill import Contact
from .site_span_agreement import SpanAgreement
from .site_span_detail import SpanDetail
from .site_span_path import SpanPath
from .site_span_residual import SpanResidual
from .site_span_texture import SpanTexture
from .site_stable_range import StableRange
from .site_stroke import Stroke
from .site_surface_loss import SurfaceLoss
from .site_surface_patch import SurfacePatch
from .site_surplus_type import SurplusType
from .site_texture_alarm import TextureAlarm
from .site_texture_loss import TextureLoss
from .site_tip_rank import TipRank
from .site_turn_review import TurnReview
from .site_unassigned import Unassigned
from .site_variant_spread import VariantSpread
from .site_visible_inventory import VisibleInventory
from .site_wave import WaveReview
from .site_wire_profile import WireProfile
from .site_zone import Zone


@dataclass
class Inventory:
    model: (
        VisibleInventory
        | MobileInventory
        | MaterialCodes
        | RegionInventory
        | MotionInventory
        | BorderLink
    )

    partial: PartialComponent | None = None
    unseen: UnseenColor | None = None
    axis: AxisDamage | None = None
    fragment: Fragment | None = None
    extra_shape: ExtraShape | None = None
    break_check: BreakCheck | None = None
    surface_patch: SurfacePatch | None = None
    recolored: Recolored | None = None
    unassigned: Unassigned | None = None
    interior: Interior | None = None
    bare_ends: BareEnds | None = None
    arc_gap: ArcGap | None = None
    arc_search: ArcSearch | None = None
    arc_review: str | None = None
    radial_scale: RadialScale | None = None
    outline: LocalDepth | None = None
    core_limit: float | None = None
    edges: InventoryEdges | None = None
    partner: Partner | None = None
    occupancy: Occupancy | None = None
    link_cells: LinkCells | None = None
    expansion: Expansion | None = None
    contrast: RegionContrast | None = None
    spread: bool = False
    scuff: Scuff | None = None
    stroke: Stroke | None = None
    origin: Origin | None = None
    depletion: Depletion | None = None
    stable_range: StableRange | None = None
    fine_change: FineChange | None = None
    overlay: Overlay | None = None
    zone: Zone | None = None
    shine: Shine | None = None
    mix_range: MixRange | None = None
    material_reconstruction: list[MaterialReconstruction] | None = None
    texture_loss: TextureLoss | TextureAlarm | None = None
    variant_spread: VariantSpread | None = None
    span_residual: SpanResidual | None = None
    span_path: SpanPath | None = None
    aligned_support: AlignedSupport | None = None
    part_detail: PartDetail | None = None
    span_detail: SpanDetail | None = None
    contact: Contact | None = None
    moving_surface: MovingSurface | None = None
    oriented_mark: OrientedMark | None = None
    dark_fraction: DarkFraction | None = None
    wire_profile: WireProfile | None = None
    link_edit: SupportPrediction | None = None
    faint_opening: FaintOpening | None = None
    color_extent: ColorExtent | None = None
    color_reach: ColorReach | None = None
    pair_review: SpanAgreement | None = None
    arc_texture: ArcTexture | None = None
    dim_span: DimSpan | None = None
    smooth_span: SmoothSpan | None = None
    rim_color: RimColor | None = None
    patch_memory: PatchMemory | None = None
    wave_review: WaveReview | None = None
    wave_mode: str = "wave_dim"
    site_completion: bool = False
    short_extra: ShortExtra | None = None
    opening_review: OpeningReview | None = None
    surface_loss: SurfaceLoss | None = None
    turn_review: TurnReview | None = None
    redirect: bool = False
    occlusion: int | None = None
    surplus_type: SurplusType | None = None
    deficit_review: SurplusType | None = None
    accessible_area: AccessibleArea | None = None
    color_choice: ColorChoice | None = None
    aperture: Aperture | None = None
    paired_boundary: PairedBoundary | None = None
    tip_rank: TipRank | None = None
    ragged_edge: RaggedEdge | None = None
    chroma_field: ChromaField | None = None
    relief: Relief | None = None
    radial_cut: RadialCut | CutExtent | None = None

    @classmethod
    def learn(
        cls,
        train,
        validation,
        seed,
        *,
        nested=False,
        patterns=False,
        presence=False,
        link=False,
        motion=False,
        exchange=False,
        local=False,
        partial=False,
        unseen=False,
        axis=False,
        axis_paths=False,
        fragment=False,
        extra_shape=False,
        break_check=False,
        surface_patch=False,
        recolored=False,
        unassigned=False,
        interior=False,
        bare_ends=False,
        end_profile=False,
        tip_rank=False,
        arc_gap=False,
        arc_search=False,
        arc_review=None,
        radial_scale=None,
        outline=None,
        outline_core=False,
        ragged_edge=False,
        edges=False,
        span_texture=False,
        span_residual=False,
        span_path=None,
        aligned_support=False,
        part_detail=None,
        span_detail=False,
        contact=False,
        moving_surface=False,
        oriented_mark=False,
        dark_fraction=None,
        wire_profile=None,
        link_edit=False,
        expansion=False,
        contrast=False,
        spread=False,
        scuff=False,
        stroke=False,
        origin=None,
        depletion=None,
        stable_range=None,
        fine_change=False,
        overlay=False,
        zone=False,
        shine=False,
        mix_range=False,
        material_reconstruction=False,
        texture_loss=False,
        variant_spread=False,
        foreground=False,
        motion_interior=False,
        motion_context=False,
        motion_frame=False,
        partner=None,
        occupancy=None,
        link_cells=None,
        faint_opening=None,
        color_extent=False,
        color_reach=False,
        pair_review=False,
        short_extra=False,
        opening_review=False,
        surface_loss=False,
        turn_review=False,
        redirect=False,
        occlusion=False,
        surplus_type=False,
        deficit_review=False,
        accessible_area=False,
        color_choice=False,
        aperture=False,
        paired_boundary=False,
        arc_texture=False,
        dim_span=False,
        dim_mask=False,
        smooth_span=None,
        rim_color=None,
        patch_memory=False,
        wave_mode=None,
        site_completion=False,
        color_fringe=False,
        chroma_field=None,
        relief=False,
        radial_cut=False,
    ):
        break_check = break_check or site_completion
        extra_shape = extra_shape or color_fringe
        fragment = (
            fragment
            or extra_shape
            or break_check
            or surface_patch
            or recolored
            or unassigned
        )
        unseen = unseen or surface_patch or recolored
        model = cls._discover(
            train,
            validation,
            seed,
            nested=nested,
            patterns=patterns,
            presence=presence,
            link=link,
            motion=motion,
            foreground=foreground,
            motion_interior=motion_interior,
            motion_context=motion_context,
            motion_frame=motion_frame,
            exchange=exchange or spread,
            local=local,
            partial=partial,
        )
        if (
            (
                arc_gap
                or arc_search
                or arc_review
                or radial_scale
                or faint_opening
                or arc_texture
                or rim_color
            )
            and model is not None
            and isinstance(model.model, MobileInventory)
        ):
            model.arc_gap = ArcGap.learn(model.model.compact, train, validation, seed)
            if arc_review and model.arc_gap is not None:
                model.arc_review = arc_review
            if rim_color and model.arc_gap is not None:
                model.rim_color = RimColor.learn(
                    model.model.compact,
                    model.arc_gap,
                    train,
                    validation,
                    seed,
                    rim_color,
                )
            if arc_texture and model.arc_gap is not None:
                model.arc_texture = ArcTexture.learn(
                    model.model.compact, model.arc_gap, validation
                )
            if faint_opening and model.arc_gap is not None:
                model.faint_opening = FaintOpening.learn(
                    model.model.compact,
                    model.arc_gap,
                    train,
                    validation,
                    seed,
                    faint_opening,
                )
            if radial_scale and model.arc_gap is not None:
                model.radial_scale = RadialScale.learn(
                    model.model.compact,
                    model.arc_gap,
                    train,
                    validation,
                    seed,
                    radial_scale,
                )
            if arc_search and model.arc_gap is not None:
                model.arc_search = ArcSearch.learn(
                    model.model.compact, model.arc_gap, validation
                )
        if (
            (color_extent or color_reach)
            and model is not None
            and isinstance(model.model, MobileInventory)
        ):
            model.color_extent = ColorExtent.learn(train, validation, seed)
            if color_reach:
                model.color_reach = ColorReach.learn(model.model.span, validation)
        if (
            pair_review
            and model is not None
            and isinstance(model.model, MobileInventory)
        ):
            model.pair_review = SpanAgreement.learn(model.model.span, train, validation)
        if (
            short_extra
            and model is not None
            and isinstance(model.model, MobileInventory)
        ):
            model.short_extra = ShortExtra.learn(model.model.span, validation)
        if redirect and model is not None and isinstance(model.model, MobileInventory):
            model.redirect = model.model.span is not None
        if (
            occlusion
            and model is not None
            and isinstance(model.model, MobileInventory)
            and model.model.span is not None
        ):
            model.occlusion = site_occlusion.margin(model.model.span, train)
        if (
            (surplus_type or deficit_review)
            and model is not None
            and isinstance(model.model, MobileInventory)
        ):
            types = SurplusType.learn(model.model.compact, train, validation)
            if surplus_type:
                model.surplus_type = types
            if deficit_review and model.model.presence is not None:
                model.deficit_review = types
        if (
            accessible_area
            and model is not None
            and isinstance(model.model, MobileInventory)
        ):
            model.accessible_area = AccessibleArea.learn(
                model.model, train, seed, learned=accessible_area == "learned"
            )
        if (
            turn_review
            and model is not None
            and isinstance(model.model, MobileInventory)
        ):
            model.turn_review = TurnReview.learn(model.model.span, train, seed)
        if (
            color_choice
            and model is not None
            and isinstance(model.model, MobileInventory)
        ):
            model.color_choice = ColorChoice.learn(train, validation, seed)
        if (
            surface_loss
            and model is not None
            and isinstance(model.model, MobileInventory)
        ):
            model.surface_loss = SurfaceLoss.learn(
                model.model.span, train, validation, seed
            )
        if (
            opening_review
            and model is not None
            and isinstance(model.model, MobileInventory)
        ):
            model.opening_review = OpeningReview.learn(
                model.model.compact, train, validation, seed
            )
        if (
            (dim_span or dim_mask)
            and model is not None
            and isinstance(model.model, MobileInventory)
        ):
            model.dim_span = DimSpan.learn(
                model.model, train, validation, seed, dim_mask=dim_mask
            )
        if (
            smooth_span
            and model is not None
            and isinstance(model.model, MobileInventory)
        ):
            model.smooth_span = SmoothSpan.learn(
                model.model.span, train, validation, seed, smooth_span
            )
        if (
            (bare_ends or end_profile or tip_rank)
            and model is not None
            and isinstance(model.model, MobileInventory)
        ):
            model.bare_ends = BareEnds.learn(
                model.model.span, train, validation, seed, end_profile
            )
            if tip_rank and model.bare_ends is not None:
                model.tip_rank = TipRank.learn(model.model.span, train, seed)
        if (
            patch_memory
            and model is not None
            and isinstance(model.model, MobileInventory)
        ):
            model.patch_memory = PatchMemory.learn(
                model.model.span, train, validation, seed
            )
        if wave_mode and model is not None and isinstance(model.model, MobileInventory):
            compact = model.model.compact
            model.wave_review = WaveReview.from_region(
                compact.boundary, compact.population.radius, train, validation, seed
            )
            model.wave_mode = wave_mode
            if wave_mode == "wave_conditional" and model.wave_review is not None:
                model.wave_review.calibrate_dim(validation)
        if interior and model is not None and isinstance(model.model, MobileInventory):
            model.interior = Interior.learn(
                model.model.compact, train, validation, seed
            )
        if spread and model is not None and isinstance(model.model, RegionInventory):
            model.spread = True
        if origin and model is not None and isinstance(model.model, RegionInventory):
            model.origin = Origin.learn(
                model.model.materials.parts, train, validation, seed, origin
            )
        if (
            stable_range
            and model is not None
            and isinstance(model.model, RegionInventory)
        ):
            model.stable_range = StableRange.learn(
                train, validation, seed, stable_range
            )
        if (
            fine_change
            and model is not None
            and isinstance(model.model, RegionInventory)
        ):
            model.fine_change = FineChange.learn(train, validation, seed)
        if overlay and model is not None and isinstance(model.model, RegionInventory):
            model.overlay = Overlay.learn(
                model.model.mix.crowd, train, validation, seed
            )
        if zone and model is not None and isinstance(model.model, RegionInventory):
            model.zone = Zone.from_crowd(model.model.mix.crowd, train, validation)
        if shine and model is not None and isinstance(model.model, RegionInventory):
            model.shine = Shine.learn(
                train, validation, seed, learned=shine == "learned"
            )
        if (
            moving_surface
            and model is not None
            and isinstance(model.model, RegionInventory)
        ):
            model.moving_surface = MovingSurface.learn(train, validation, seed)
        if (
            oriented_mark
            and model is not None
            and isinstance(model.model, RegionInventory)
        ):
            model.oriented_mark = OrientedMark.learn(
                model.model.materials.parts, train, validation, seed
            )
        if (
            dark_fraction
            and model is not None
            and isinstance(model.model, RegionInventory)
        ):
            model.dark_fraction = DarkFraction.learn(
                model.model.materials.parts, train, validation, seed, dark_fraction
            )
        if mix_range and model is not None and isinstance(model.model, RegionInventory):
            model.mix_range = MixRange.learn(model.model.mix, train, validation)
        if (
            texture_loss
            and model is not None
            and isinstance(model.model, RegionInventory)
        ):
            args = (model.model.materials.parts, train, validation, seed)
            if texture_loss in ("neural", "paired", "fused"):
                model.texture_loss = TextureAlarm.learn(*args, mode=texture_loss)
            else:
                model.texture_loss = TextureLoss.learn(
                    *args, learned=texture_loss == "learned"
                )
        if (
            material_reconstruction
            and model is not None
            and isinstance(model.model, RegionInventory)
        ):
            model.material_reconstruction = MaterialReconstruction.learn(
                model.model.materials.parts, train, validation, seed
            )
        if (
            variant_spread
            and model is not None
            and isinstance(model.model, MotionInventory)
        ):
            model.variant_spread = VariantSpread.learn(
                model.model.detector, train, validation, seed
            )
        if depletion and model is not None and isinstance(model.model, RegionInventory):
            model.depletion = Depletion.learn(
                model.model.materials.parts, train, validation, seed, depletion
            )
        if stroke and model is not None and isinstance(model.model, RegionInventory):
            model.stroke = Stroke.learn(
                model.model.materials.parts, train, validation, seed
            )
        if scuff and model is not None and isinstance(model.model, RegionInventory):
            model.scuff = Scuff.learn(model.model.mix, train, validation, seed)
        if contrast and model is not None and isinstance(model.model, RegionInventory):
            model.contrast = RegionContrast.learn(model.model, train, validation)
        if (
            aligned_support
            and model is not None
            and isinstance(model.model, BorderLink)
        ):
            model.aligned_support = AlignedSupport.learn(
                model.model.bridge, train, validation, seed
            )
        if part_detail and model is not None and isinstance(model.model, BorderLink):
            registration = (
                model.aligned_support.registration if model.aligned_support else None
            )
            model.part_detail = PartDetail.learn(
                model.model.bridge, train, validation, seed, part_detail, registration
            )
        if span_detail and model is not None and isinstance(model.model, BorderLink):
            model.span_detail = SpanDetail.learn(
                model.model.bridge, train, validation, seed
            )
        if contact and model is not None and isinstance(model.model, BorderLink):
            reg = model.part_detail.registration if model.part_detail else None
            model.contact = Contact.learn(model.model.bridge, train, seed, reg)
        if link_edit and model is not None and isinstance(model.model, BorderLink):
            model.link_edit = SupportPrediction.learn(
                model.model.bridge, train, validation, seed
            )
        if wire_profile and model is not None and isinstance(model.model, BorderLink):
            detail = model.span_detail or SpanDetail.learn(
                model.model.bridge, train, validation, seed
            )
            if detail is not None:
                model.wire_profile = WireProfile.learn(
                    detail.section, train, seed, wire_profile
                )
        if span_path and model is not None and isinstance(model.model, BorderLink):
            model.span_path = SpanPath.learn(
                model.model.bridge, train, validation, seed, span_path
            )
        if expansion and model is not None and isinstance(model.model, BorderLink):
            model.expansion = Expansion.learn(model.model.bridge, train)
        if link_cells and model is not None and isinstance(model.model, BorderLink):
            model.link_cells = LinkCells.learn(
                model.model.bridge, train, validation, seed, link_cells
            )
        if occupancy and model is not None and isinstance(model.model, RegionInventory):
            model.occupancy = Occupancy.learn(
                model.model.mix, train, validation, seed, occupancy
            )
        if partner and model is not None and isinstance(model.model, BorderLink):
            model.partner = Partner.learn(
                model.model.bridge, train, validation, seed, partner
            )
        if (
            (span_texture or span_residual)
            and model is not None
            and isinstance(model.model, BorderLink)
        ):
            model.model.texture = SpanTexture.learn(model.model.bridge, train, seed)
            if span_residual and model.model.texture is not None:
                model.span_residual = SpanResidual.learn(
                    model.model.texture, model.model.bridge, validation
                )
        if (
            (edges or aperture or paired_boundary)
            and model is not None
            and isinstance(model.model, MobileInventory)
        ):
            model.edges = InventoryEdges.learn(
                model.model, train, validation, seed, model.arc_gap, model.arc_search
            )
            if paired_boundary and model.edges is not None:
                model.paired_boundary = PairedBoundary.learn(
                    model.model.compact, train, seed
                )
            if aperture and model.edges is not None:
                model.aperture = Aperture.learn(
                    model.model.compact, train, validation, seed
                )
        if ragged_edge and outline is None:
            raise ValueError("Ragged edge refinement requires an outline model")
        if outline_core and outline is None:
            raise ValueError("Outline core requires an outline model")
        if outline is not None and model is not None:
            if outline not in ("stat", "learned"):
                raise ValueError(f"Unknown outline method {outline}")
            inspector = OutlineInspector.learn(train, validation, seed)
            if inspector is not None:
                model.outline = inspector.models[outline]
                if ragged_edge:
                    model.ragged_edge = RaggedEdge.learn(train, seed)
                if outline_core:
                    model.core_limit = typical_peak(model.outline.outline, validation)
        if unseen and model is not None:
            model.unseen = UnseenColor.learn(train, validation)
        if (
            (axis or fragment or axis_paths)
            and model is not None
            and isinstance(model.model, VisibleInventory)
        ):
            model.axis = AxisDamage.learn(
                model.model.mass, train, validation, seed, paths=axis_paths
            )
        if fragment and model is not None and model.axis is not None:
            model.fragment = Fragment.learn(train, model.model.mass, model.axis.scale)
            if unassigned and model.fragment is not None:
                model.unassigned = Unassigned.learn(
                    model.model.mass, model.fragment, train, validation
                )
            if recolored and model.fragment is not None:
                model.recolored = Recolored.learn(
                    model.model.mass, model.fragment, train, seed
                )
            if surface_patch and model.fragment is not None:
                model.surface_patch = SurfacePatch.learn(
                    model.model.mass, model.fragment, train, seed
                )
            if break_check and model.fragment is not None:
                model.site_completion = site_completion
                model.break_check = BreakCheck.learn(
                    model.fragment, model.model.mass, validation
                )
            if extra_shape and model.fragment is not None:
                model.extra_shape = ExtraShape.learn(
                    model.fragment, model.model.mass, train, validation, seed
                )
                if model.extra_shape is not None:
                    model.extra_shape.fringe = color_fringe
        if model is not None and chroma_field is not None:
            if chroma_field not in ("learned", "direct", "neural"):
                raise ValueError(f"Unknown chroma field method {chroma_field}")
            model.chroma_field = ChromaField.learn(
                train, validation, seed, learned=chroma_field != "direct"
            )
            if chroma_field == "neural" and model.chroma_field is not None:
                model.chroma_field.calibrate_neural(train, validation)
        if model is not None and relief:
            model.relief = Relief.learn(train, validation, seed)
        if model is not None and radial_cut:
            if radial_cut not in (True, "selected"):
                raise ValueError(f"Unknown radial cut mode {radial_cut}")
            detector = CutExtent if radial_cut == "selected" else RadialCut
            model.radial_cut = detector.learn(train, validation, seed)
        return model

    @classmethod
    def _discover(
        cls,
        train,
        validation,
        seed,
        *,
        nested,
        patterns,
        presence,
        link,
        motion,
        foreground,
        motion_interior,
        motion_context,
        motion_frame,
        exchange,
        local,
        partial,
    ):
        """Try stable sites, moving parts, materials, paired supports and motion groups."""
        exchange = exchange or local
        patterns = patterns or exchange
        link = link or motion
        table = weights(train, seed)
        layout = VisibleInventory.learn_from_mass(train, validation, seed, table=table)
        if layout is not None:
            return cls(layout)
        mobile, _ = MobileInventory.learn(train, validation, seed, table=table)
        if mobile is not None:
            if presence:
                mobile.fit_checks(train, validation, seed, presence=True)
            if partial:
                return cls(
                    mobile,
                    PartialComponent.learn(mobile.compact, train, validation, seed),
                )
            return cls(mobile)
        materials = MaterialCodes.learn(train, validation, seed)
        if materials is None:
            if link:
                pair = BorderLink.learn(train, validation, seed)
                if pair is not None:
                    return cls(pair)
            if motion:
                moving = MotionInventory.learn(
                    train,
                    validation,
                    seed,
                    foreground=foreground,
                    motion_interior=motion_interior,
                    motion_context=motion_context,
                    motion_frame=motion_frame,
                )
                if moving is not None:
                    return cls(moving)
            return None
        if nested or patterns:
            inventory = RegionInventory.learn(materials, train, validation, seed)
            if inventory is not None:
                if patterns:
                    inventory.patterns = Patterns.learn(
                        inventory.materials.parts, train, validation, seed
                    )
                if exchange:
                    inventory.exchange = Exchange.learn(
                        inventory.materials, train, seed
                    )
                if local and inventory.exchange is not None:
                    inventory.local = LocalPatches.learn(
                        inventory.materials.parts, train, validation
                    )
                return cls(inventory)
        return cls(materials)

    def options(self, image):
        if isinstance(self.model, MobileInventory):
            return self.model.options(image, turns=True)
        if isinstance(self.model, (MaterialCodes, RegionInventory, BorderLink)):
            return self.model.options(image)
        if isinstance(self.model, MotionInventory):
            return {"motion": self.model.predict(image)}
        return {"layout": self.model.predict(image)}

    def predict(self, image):
        sources = {}
        if (
            self.turn_review is None
            and not self.redirect
            and self.occlusion is None
            and self.deficit_review is None
        ):
            prior = self._predict(image, sources=sources)
        else:
            records = []
            masks = self.model.options(image, turns=True, records=records)
            prior = self._predict(
                image, self._mobile_prior(image, masks), sources=sources
            )
        if self.short_extra is not None:
            prior = self.short_extra.predict(self.model.span, image, prior)
        if self.opening_review is not None:
            prior = self.opening_review.predict(image, prior)
        if self.surface_loss is not None:
            prior = self.surface_loss.predict(self.model.span, image, prior)
        if self.turn_review is not None:
            prior = self.turn_review.predict(image, prior, masks, records)
        if self.color_choice is not None:
            prior = self.color_choice.predict(image, prior)
        if (
            self.paired_boundary is not None
            and "edge" in sources
            and np.array_equal(prior, sources["edge"])
        ):
            prior = self.paired_boundary.predict(image, prior)
        if "outline" in sources and np.array_equal(prior, sources["outline"]):
            prior = self.ragged_edge.predict(image, prior, self.outline.width)
        if self.tip_rank is not None:
            prior = self.tip_rank.predict(self.bare_ends, self.model.span, image, prior)
        if self.color_reach is not None and any(
            key in sources and np.array_equal(prior, sources[key])
            for key in ("edge", "color")
        ):
            prior = self.color_reach.predict(image, prior)
        if self.surface_patch is not None:
            prior = self.surface_patch.predict(
                self.model.mass, self.unseen, image, prior
            )
        if self.recolored is not None:
            prior = self.recolored.predict(self.unseen, image, prior)
        if self.unassigned is not None:
            prior = self.unassigned.predict(self.model.mass, image, prior)
        if self.site_completion and self.break_check is not None:
            prior = self.break_check.review(
                self.fragment, self.model.mass, image, prior
            )
        if self.redirect:
            prior = redirect_review(image, self.model.span, prior, records)
        if self.occlusion is not None:
            prior = site_occlusion.review(
                image, self.model, prior, records, self.occlusion
            )
        if self.surplus_type is not None:
            prior = self.surplus_type.predict(self.model.compact, image, prior)
        if self.deficit_review is not None:
            prior = review_deficit(
                self.model.compact, self.deficit_review, image, masks, prior
            )
        if self.accessible_area is not None:
            prior = self.accessible_area.predict(self.model, image, prior)
        if self.arc_review is not None:
            prior = review_arc(
                self.model.compact, self.arc_gap, image, prior, self.arc_review
            )
        if self.chroma_field is not None:
            prior = self.chroma_field.predict(image, prior)
        if self.relief is not None:
            prior = self.relief.predict(image, prior)
        if self.radial_cut is not None:
            prior = self.radial_cut.predict(image, prior)
        return prior

    def _predict(self, image, initial=None, *, sources=None):
        prior = self._inventory(image) if initial is None else initial
        if self.partner is not None:
            prior = self.partner.predict(self.model.bridge, image, prior)
        if self.interior is not None:
            prior = self.interior.predict(self.model.compact, image, prior, self.unseen)
        if self.bare_ends is not None:
            prior = self.bare_ends.predict(self.model, image, prior)
        if self.arc_gap is not None:
            prior = self.arc_gap.predict(self.model.compact, image, prior)
        if self.arc_search is not None:
            prior = self.arc_search.predict(
                self.model.compact, self.arc_gap, image, prior
            )
        if self.color_extent is not None:
            colored = self.color_extent.predict(image, prior)
            if (
                self.color_reach is not None
                and sources is not None
                and colored is not prior
            ):
                sources["color"] = colored.copy()
            prior = colored
        if self.radial_scale is not None:
            prior = self.radial_scale.predict(self.model.compact, image, prior)
        if self.unseen is not None:
            prior = self.unseen.predict(image, prior)
        outline_mask = None
        if self.outline is not None and not prior.any():
            prior = self.outline.masks(image)["grow9"]
            if (
                self.core_limit is not None or self.ragged_edge is not None
            ) and prior.any():
                outline_mask = prior.copy()
        edge_warning = None
        if self.edges is not None and not prior.any():
            prior = self.edges.predict(self.model, image, prior)
            if (
                sources is not None
                and (self.paired_boundary is not None or self.color_reach is not None)
                and prior.any()
            ):
                sources["edge"] = prior.copy()
            if self.aperture is not None and prior.any():
                edge_warning = prior.copy()
        if self.faint_opening is not None:
            prior = self.faint_opening.predict(self.model.compact, image, prior)
        if self.arc_texture is not None:
            prior = self.arc_texture.predict(
                self.model.compact, self.arc_gap, image, prior
            )
        dim_warning = None
        if self.dim_span is not None and not prior.any():
            prior = self.dim_span.predict(image, prior)
            if prior.any() and self.dim_span.segmenter is not None:
                dim_warning = prior.copy()
        if self.smooth_span is not None:
            prior = self.smooth_span.predict(image, prior)
        if self.rim_color is not None:
            prior = self.rim_color.predict(self.model.compact, image, prior)
        if self.bare_ends is not None and self.bare_ends.profile is not None:
            prior = self.bare_ends.profile.predict(
                self.bare_ends, self.model.span, image, prior
            )
        if self.patch_memory is not None:
            prior = self.patch_memory.predict(image, prior)
        if self.wave_review is not None:
            prior = self.wave_review.predict(image, prior, self.wave_mode)
        if edge_warning is not None and np.array_equal(prior, edge_warning):
            prior = self.aperture.predict(image, prior)
        if dim_warning is not None and np.array_equal(prior, dim_warning):
            prior = self.dim_span.complete(image, prior)
        if outline_mask is not None and np.array_equal(prior, outline_mask):
            if self.core_limit is not None:
                prior = near_core(
                    prior,
                    depth(self.outline.outline, image),
                    self.core_limit,
                    self.outline.width,
                )
            if sources is not None and self.ragged_edge is not None:
                sources["outline"] = prior.copy()
        if self.fragment is not None and prior.any():
            if self.extra_shape is not None:
                refined = self.extra_shape.predict(self.model.mass, image, prior)
                if refined is not prior:
                    return refined
            refined = self.fragment.predict(self.model.mass, image, prior)
            if self.break_check is None or refined is prior:
                return refined
            prior = refined
        if self.break_check is not None:
            completed = self.break_check.predict(self.fragment, self.model.mass, image)
            if completed is not None:
                return completed
            if prior.any():
                return prior
        if self.occupancy is not None:
            prior = self.occupancy.predict(self.model.mix, image, prior)
        if self.contrast is not None:
            prior = self.contrast.predict(self.model.materials, image, prior)
        if self.spread:
            prior = spread_warning(self.model, image, prior)
        if self.stroke is not None:
            prior = self.stroke.predict(image, prior)
        if self.scuff is not None:
            prior = self.scuff.predict(self.model.mix, image, prior)
        if self.origin is not None:
            prior = self.origin.predict(image, prior)
        if self.depletion is not None:
            prior = self.depletion.predict(image, prior)
        if self.stable_range is not None:
            prior = self.stable_range.predict(image, prior)
        if self.fine_change is not None:
            prior = self.fine_change.predict(image, prior)
        if self.overlay is not None:
            prior = self.overlay.predict(self.model.mix.crowd, image, prior)
        if self.zone is not None:
            prior = self.zone.refine(image, prior)
        if self.shine is not None:
            prior = self.shine.predict(image, prior)
        if self.mix_range is not None:
            prior = self.mix_range.predict(self.model.mix, image, prior)
        if self.material_reconstruction:
            prior = MaterialReconstruction.predict(
                self.material_reconstruction, image, prior
            )
        if self.texture_loss is not None:
            prior = self.texture_loss.predict(image, prior)
        if self.moving_surface is not None:
            prior = self.moving_surface.predict(image, prior)
        if self.oriented_mark is not None:
            prior = self.oriented_mark.predict(image, prior)
        if self.dark_fraction is not None:
            prior = self.dark_fraction.predict(image, prior)
        if self.variant_spread is not None:
            prior = self.variant_spread.predict(image, prior)
        if self.expansion is not None:
            prior = self.expansion.predict(self.model.bridge, image, prior)
        if self.link_cells is not None:
            prior = self.link_cells.predict(self.model.bridge, image, prior)
        if self.span_residual is not None:
            prior = self.span_residual.predict(self.model.bridge, image, prior)
        if self.span_path is not None:
            prior = self.span_path.predict(self.model.bridge, image, prior)
        if self.aligned_support is not None:
            prior = self.aligned_support.predict(self.model.bridge, image, prior)
        if self.part_detail is not None:
            prior = self.part_detail.predict(self.model.bridge, image, prior)
        if self.span_detail is not None:
            prior = self.span_detail.predict(image, prior)
        if self.contact is not None:
            prior = self.contact.predict(self.model.bridge, image, prior)
        if self.wire_profile is not None:
            prior = self.wire_profile.predict(image, prior)
        if self.link_edit is not None:
            prior = self.link_edit.refine(self.model.bridge, image, prior)
        if self.axis is not None:
            return self.axis.options(self.model.mass, image, prior)["axis"]
        return prior

    def _mobile_prior(self, image, masks):
        prior = self.model.select(masks, turns=True)
        if self.pair_review is not None:
            prior = self.pair_review.review(image, self.model.span, masks, prior)
        if self.partial is not None:
            prior = self.partial.predict(self.model.compact, image, prior)
        return prior

    def _inventory(self, image):
        if isinstance(self.model, MobileInventory):
            return self._mobile_prior(image, self.model.options(image, turns=True))
        return self.model.predict(image)

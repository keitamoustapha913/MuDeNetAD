"""Refit the shared route selector and all stages used by a repeated inventory."""

import json
import lzma
import sys
from pathlib import Path

import cv2 as cv
import torch

from .color_distance import SharedInspector
from .data import load_normals
from .fine_surface_check import evaluate_detector


class Selected:
    def __init__(self, model):
        self.model = model
        self.limits = {}

    def masks(self, image):
        return {"selected": self.model.predict(image)}


def run(
    root,
    seed,
    *,
    peak=False,
    majority=False,
    detail=False,
    shape=False,
    texture=False,
    neighbors=False,
    components=False,
    surplus=False,
    segment=False,
    strand=False,
    junction=False,
    imprint=False,
    tint=False,
    spin=False,
    overhang=False,
    core_surface=False,
    memory=False,
    repair=False,
    boundary=False,
    fragments=False,
    connections=False,
    silhouettes=False,
    cuts=False,
    profiles=False,
    outlines=False,
    traces=False,
    supported_traces=False,
    practice_selection=False,
    local_traces=False,
    palette=None,
    abundance=False,
    linked_count=False,
    extended=False,
    spatial_tip=False,
    opening=False,
    closed_edges=False,
    trim_edges=False,
    density=False,
    confirmed_dim=False,
    compact_finish=False,
    outline_consent=False,
    gap_practice=False,
    axis_review=False,
):
    from .color_majority import MajorityInspector
    from .color_mass_gate import PeakInspector
    from .component_inspector import ComponentInspector
    from .core_surface import CoreInspector
    from .imprint import ImprintInspector
    from .interior_memory import MemoryInspector
    from .island_detail import DetailInspector
    from .island_segment import SegmentInspector
    from .island_surplus import SurplusInspector
    from .junction import JunctionInspector
    from .neighborhood_inspector import NeighborhoodInspector
    from .outline_inspector import ShapeInspector
    from .overhang import OverhangInspector
    from .region_repair import RepairInspector
    from .spin import SpinInspector
    from .strand import StrandInspector
    from .texture_inspector import TextureInspector
    from .tint import TintInspector

    train = load_normals(root / "train/good")
    val = load_normals(root / "validation/good")
    inspector = (
        MajorityInspector if majority else PeakInspector if peak else SharedInspector
    )
    if detail:
        inspector = DetailInspector
    if shape:
        inspector = ShapeInspector
    if texture:
        inspector = TextureInspector
    if neighbors:
        inspector = NeighborhoodInspector
    if components:
        inspector = ComponentInspector
    if surplus:
        inspector = SurplusInspector
    if segment:
        inspector = SegmentInspector
    if strand:
        inspector = StrandInspector
    if junction:
        inspector = JunctionInspector
    if imprint:
        inspector = ImprintInspector
    if tint:
        inspector = TintInspector
    if spin:
        inspector = SpinInspector
    if overhang:
        inspector = OverhangInspector
    if core_surface:
        inspector = CoreInspector
    if memory:
        inspector = MemoryInspector
    if repair:
        inspector = RepairInspector
    if boundary:
        from .proposal_diffusion import BoundaryInspector

        inspector = BoundaryInspector
    if fragments:
        from .fragment_inspector import FragmentInspector

        inspector = FragmentInspector
    if connections:
        from .connection_inspector import ConnectionInspector

        inspector = ConnectionInspector
    if silhouettes:
        from .silhouette_inspector import SilhouetteInspector

        inspector = SilhouetteInspector
    if cuts:
        from .cut_shape import CutInspector

        inspector = CutInspector
    if profiles:
        from .profile_inspector import ProfileInspector

        inspector = ProfileInspector
    if outlines:
        from .insert_outline import OutlineInspector

        inspector = OutlineInspector
    if traces:
        from .trace_inspector import TraceInspector

        inspector = TraceInspector
    if supported_traces:
        from .trace_inspector import SupportedTraceInspector

        inspector = SupportedTraceInspector
    if practice_selection:
        from .practice_selection import PracticeInspector

        inspector = PracticeInspector
    if local_traces:
        from .trace_inspector import LocalTraceInspector

        inspector = LocalTraceInspector
    if abundance:
        from .abundance_inspector import AbundanceInspector

        inspector = AbundanceInspector
    if linked_count:
        from .linked_count import LinkedCount

        inspector = LinkedCount
    if extended:
        from .outline_extension import ExtendedInspector

        inspector = ExtendedInspector
    if spatial_tip:
        from .spatial_tip import SpatialTip

        inspector = SpatialTip
    if opening:
        from .opening_inspector import OpeningInspector

        inspector = OpeningInspector
    if closed_edges:
        from .edge_inspector import EdgeInspector

        inspector = EdgeInspector
    if trim_edges:
        from .trim_inspector import TrimInspector

        inspector = TrimInspector
    if density:
        from .density_inspector import DensityInspector

        inspector = DensityInspector
    if confirmed_dim:
        from .confirmed_dim import DimInspector

        inspector = DimInspector
    if compact_finish:
        from .finish_inspector import FinishInspector

        inspector = FinishInspector
    if outline_consent:
        from .consent_inspector import ConsentInspector

        inspector = ConsentInspector
    if gap_practice:
        from .gap_inspector import GapInspector

        inspector = GapInspector
    if axis_review:
        from .axis_review import AxisReview

        inspector = AxisReview
    if palette is not None:
        from .palette_inspector import learn

        model = learn(train, val, seed, palette)
    else:
        model = inspector.learn(train, val, seed)
    data = evaluate_detector(root, Selected(model))
    return {
        "route": model.route,
        "images": {
            k: [t, *v.get("selected", [0, 0])] for k, (t, v) in data["images"].items()
        },
    }


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    seed = int(sys.argv[1])
    data = run(
        Path(sys.argv[2]),
        seed,
        peak="--peak" in sys.argv[4:],
        majority="--majority" in sys.argv[4:],
        detail="--detail" in sys.argv[4:],
        shape="--shape" in sys.argv[4:],
        texture="--texture" in sys.argv[4:],
        neighbors="--neighbors" in sys.argv[4:],
        components="--components" in sys.argv[4:],
        surplus="--surplus" in sys.argv[4:],
        segment="--segment" in sys.argv[4:],
        strand="--strand" in sys.argv[4:],
        junction="--junction" in sys.argv[4:],
        imprint="--imprint" in sys.argv[4:],
        tint="--tint" in sys.argv[4:],
        spin="--spin" in sys.argv[4:],
        overhang="--overhang" in sys.argv[4:],
        core_surface="--core-surface" in sys.argv[4:],
        memory="--memory" in sys.argv[4:],
        repair="--repair" in sys.argv[4:],
        boundary="--boundary" in sys.argv[4:],
        fragments="--fragments" in sys.argv[4:],
        connections="--connections" in sys.argv[4:],
        silhouettes="--silhouettes" in sys.argv[4:],
        cuts="--cuts" in sys.argv[4:],
        profiles="--profiles" in sys.argv[4:],
        outlines="--outlines" in sys.argv[4:],
        traces="--traces" in sys.argv[4:],
        supported_traces="--supported-traces" in sys.argv[4:],
        practice_selection="--practice-selection" in sys.argv[4:],
        local_traces="--local-traces" in sys.argv[4:],
        abundance="--abundance" in sys.argv[4:],
        linked_count="--linked-count" in sys.argv[4:],
        extended="--extended" in sys.argv[4:],
        spatial_tip="--spatial-tip" in sys.argv[4:],
        opening="--opening" in sys.argv[4:],
        closed_edges="--closed-edges" in sys.argv[4:],
        trim_edges="--trim-edges" in sys.argv[4:],
        density="--density" in sys.argv[4:],
        confirmed_dim="--confirmed-dim" in sys.argv[4:],
        compact_finish="--compact-finish" in sys.argv[4:],
        outline_consent="--outline-consent" in sys.argv[4:],
        gap_practice="--gap-practice" in sys.argv[4:],
        axis_review="--axis-review" in sys.argv[4:],
        palette=next(
            (
                mode
                for mode in ("hard", "soft", "stable")
                if "--palette-" + mode in sys.argv[4:]
            ),
            None,
        ),
    )
    with lzma.open(Path(sys.argv[3]) / f"{seed}.json.xz", "wt") as stream:
        json.dump(data, stream, separators=(",", ":"), allow_nan=False)

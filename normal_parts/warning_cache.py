"""Recompute mobile predictions and store packed masks for boundary research."""

import lzma
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from .data import load_normals, read
from .linked_count import LinkedCount


def paths(root):
    return sorted((root / "test").glob("*/*.png"))


def pack(mask):
    return np.packbits(mask).tobytes()


def unpack(data, shape):
    if len(data) != (int(np.prod(shape)) + 7) // 8:
        raise ValueError("Wrong number of packed bytes")
    return (
        np.unpackbits(np.frombuffer(data, np.uint8), count=int(np.prod(shape)))
        .reshape(shape)
        .astype(bool)
    )


def score(mask, truth):
    return [int(truth.sum()), int((mask & truth).sum()), int(mask.sum())]


def verified_masks(root, folder, seed, record):
    from localization_metrics import load_mask

    seen = set()
    with lzma.open(folder / f"{seed}.bin.xz", "rb") as stream:
        for path in paths(root):
            key = path.parent.name + "/" + path.stem
            im = read(path)
            mask = unpack(
                stream.read((im.shape[0] * im.shape[1] + 7) // 8), im.shape[:2]
            )
            truth = (
                load_mask(root, path.parent.name, path, mask.shape)
                if path.parent.name != "good"
                else np.zeros_like(mask)
            )
            if score(mask, truth) != record["images"].get(key) or key in seen:
                raise ValueError(f"Different integrated counts on {seed}/{key}")
            seen.add(key)
            yield key, im, mask, truth
        if stream.read(1) or seen != record["images"].keys():
            raise ValueError("Incomplete test set")


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    root = Path(sys.argv[1])
    seed = int(sys.argv[2])
    inspector = LinkedCount
    if "--trim-edges" in sys.argv[4:]:
        from .trim_inspector import TrimInspector

        inspector = TrimInspector
    if "--spatial-tip" in sys.argv[4:]:
        from .spatial_tip import SpatialTip

        inspector = SpatialTip
    if "--protected-growth" in sys.argv[4:]:
        from .protected_growth import ProtectedGrowth

        inspector = ProtectedGrowth
    if "--anchor-review" in sys.argv[4:]:
        from .anchor_review import AnchorReview

        inspector = AnchorReview
    if "--regional" in sys.argv[4:]:
        from .patch_mass import RegionalInspector

        inspector = RegionalInspector
    if "--regional-rescue" in sys.argv[4:]:
        from .patch_mass import RegionalRescue

        inspector = RegionalRescue
    if "--turn-support" in sys.argv[4:]:
        from .turn_support import TurnInspector

        inspector = TurnInspector
    if "--motif-gap" in sys.argv[4:]:
        from .motif_gap import GapReview

        inspector = GapReview
    if "--strip-practice" in sys.argv[4:]:
        from .strip_practice import StripInspector

        inspector = StripInspector
    if "--edge-teacher" in sys.argv[4:]:
        from .edge_teacher import EdgeInspector

        inspector = EdgeInspector
    if "--radial-profile" in sys.argv[4:]:
        from .radial_profile import RadialInspector

        inspector = RadialInspector
    if "--variable-lines" in sys.argv[4:]:
        from .variable_lines import LineInspector

        inspector = LineInspector
    if "--paired-detail" in sys.argv[4:]:
        from .paired_detail import DetailInspector

        inspector = DetailInspector
    model = inspector.learn(
        load_normals(root / "train/good"), load_normals(root / "validation/good"), seed
    )
    if model.route != "mobile":
        raise ValueError("Expected mobile route")
    with lzma.open(Path(sys.argv[3]), "xb") as out:
        for path in paths(root):
            out.write(pack(model.predict(read(path))))

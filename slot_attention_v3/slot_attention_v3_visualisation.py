
import random
from typing import Dict, List, Optional, Sequence, Tuple
from pathlib import Path

import numpy as np
import torch
# import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont


# ------------------------------
# Visualization
# ------------------------------

def make_grid(tensors, nrow=8, padding=2):
    tensors = [t.detach().cpu() for t in tensors]
    c, h, w = tensors[0].shape
    nrow = max(1, min(nrow, len(tensors)))
    ncol = (len(tensors) + nrow - 1) // nrow
    grid = torch.zeros(c, ncol * h + padding * (ncol - 1), nrow * w + padding * (nrow - 1))
    for idx, t in enumerate(tensors):
        r, cc = divmod(idx, nrow)
        y, x = r * (h + padding), cc * (w + padding)
        grid[:, y:y+h, x:x+w] = t
    return grid

def save_image(tensor, fp):
    arr = (tensor.clamp(0, 1).permute(1, 2, 0).numpy() * 255.0).astype(np.uint8)
    Image.fromarray(arr).save(fp)


def denormalize_image(x: torch.Tensor) -> torch.Tensor:
    mean = x.new_tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std = x.new_tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
    return (x * std + mean).clamp(0, 1)



def _add_tile_label(tile: torch.Tensor, label: str) -> torch.Tensor:
    arr = (tile.detach().cpu().clamp(0, 1).permute(1, 2, 0).numpy() * 255).astype(np.uint8)
    img = Image.fromarray(arr)
    draw = ImageDraw.Draw(img)
    try:
        font = ImageFont.truetype('DejaVuSans.ttf', 14)
    except Exception:
        font = ImageFont.load_default()
    draw.rectangle([4, 4, min(img.width - 4, 10 + 8 * len(label)), 24], fill=(0, 0, 0))
    draw.text((8, 8), label, fill=(255, 255, 255), font=font)
    # PIL->NumPy via np.asarray can return a read-only view; force a writable copy for torch.
    return torch.from_numpy(np.array(img, copy=True)).permute(2, 0, 1).float() / 255.0


def _mask_to_rgb(mask: torch.Tensor) -> torch.Tensor:
    colors = torch.tensor([
        [0.95, 0.25, 0.25], [0.25, 0.95, 0.25], [0.25, 0.25, 0.95], [0.95, 0.95, 0.25],
        [0.95, 0.25, 0.95], [0.25, 0.95, 0.95], [0.95, 0.55, 0.25], [0.55, 0.25, 0.95],
    ], dtype=mask.dtype, device=mask.device)
    rgb = colors[random.randint(0, colors.size(0) - 1)].view(3, 1, 1) * mask.unsqueeze(0)
    return rgb.clamp(0, 1).cpu()


def _upsample_mask_for_visualization(mask: torch.Tensor, image_hw: Tuple[int, int]) -> torch.Tensor:
    """Resize slot masks from patch-grid resolution to image resolution for overlays."""
    if mask.ndim != 2:
        raise ValueError(f"Expected mask with shape [H, W], got {tuple(mask.shape)}")
    target_h, target_w = int(image_hw[0]), int(image_hw[1])
    if tuple(mask.shape) == (target_h, target_w):
        return mask
    up = F.interpolate(
        mask.unsqueeze(0).unsqueeze(0).float(),
        size=(target_h, target_w),
        mode="bilinear",
        align_corners=False,
    )
    return up[0, 0].clamp(0, 1).cpu()


def save_slot_visualization(images: torch.Tensor, out: Dict[str, torch.Tensor], path: Path, max_slots: int = 12):
    path.parent.mkdir(parents=True, exist_ok=True)
    if images.ndim == 3:
        img = denormalize_image(images.cpu())
    elif images.ndim == 4:
        img = denormalize_image(images[0].cpu())
    else:
        raise ValueError(
            "images must have shape [3, H, W] or [B, 3, H, W], "
            f"got {tuple(images.shape)}"
        )
    image_hw = tuple(img.shape[-2:])
    tiles = [_add_tile_label(img, "input")]
    alpha = out["alpha_masks"][0].detach().cpu()
    slot_types = out["slot_types"].cpu().tolist()
    retired = out["retired_mask"][0].detach().cpu().tolist() if out.get("retired_mask") is not None else [False] * len(slot_types)
    merged = out["merged_mask"][0].detach().cpu().tolist() if out.get("merged_mask") is not None else [False] * len(slot_types)

    for idx in range(min(max_slots, alpha.size(0))):
        mask = _upsample_mask_for_visualization(alpha[idx], image_hw)
        rgb = (0.65 * img + 0.35 * _mask_to_rgb(mask)).clamp(0, 1)
        prefix = "obj" if slot_types[idx] == 0 else ("bg" if slot_types[idx] == 1 else "reg")
        suffix = ""
        if merged[idx]:
            suffix += " M"
        if retired[idx]:
            suffix += " R"
        tiles.append(_add_tile_label(rgb, f"{prefix}{idx}{suffix}"))
        tiles.append(_add_tile_label(mask.unsqueeze(0).repeat(3, 1, 1), f"alpha{idx}"))

    grid = make_grid(tiles, nrow=4, padding=2)
    save_image(grid, str(path))


if __name__ == "__main__":
    # Example usage
    images = torch.rand(1, 3, 128, 128)  # Random input image
    out = {
        "alpha_masks": torch.rand(1, 5, 32, 32),  # Random alpha masks for 5 slots
        "slot_types": torch.tensor([0, 0, 1, 2, 0]),  # Random slot types
        # "retired_mask": torch.tensor([[False, True, False, False, True]]),  # Random retired mask
        # "merged_mask": torch.tensor([[False, False, True, False, False]]),  # Random merged mask
    }
    save_slot_visualization(images, out, Path("slot_visualization.png"), max_slots=5)

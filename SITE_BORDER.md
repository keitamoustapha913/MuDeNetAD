# Recovering faint boundaries on extra objects

In pushpin photo 049, the [previous detector](SITE_STAIN.md) found 646 of 1,207 marked pixels. Part of the object beside a transparent wall had much weaker color than the central region. The color threshold used to find the object also cut off that side.

We use the existing normal-only stationary route and its [compact surplus check](SITE_PIECE.md). For an extra piece, we estimate its axes from the visible pixels and take the central 98% of coordinates on each axis. We extend each edge one pixel at a time while 60% of the strip has color strength above 40% of the learned foreground cutoff. We stop at the first unsupported strip or after one object width. We keep the original mask and fill the resulting oriented rectangle. This assumes a compact shape and can include background. No product name or fixed tray coordinates are supplied.

## Development results

| Color threshold as fraction of learned cutoff | Required coverage | Structural Dice, seed 42 | Seed 7 |
|---|---:|---:|---:|
| Previous, no expansion | — | 83.52% | 83.77% |
| 1.00 | 60% | 83.97% | 84.22% |
| 0.75 | 60% | 84.03% | 84.28% |
| 0.50 | 60% | 84.87% | 85.11% |
| 0.25 | 60% | 84.79% | 85.03% |
| 0.50 | 40% | 84.99% | 85.22% |
| 0.50 | 80% | 84.75% | 84.99% |
| 0.40 | 60% | **85.11%** | **85.35%** |

The last setting was selected after examining benchmark errors and comparing alternatives. Eight photos changed in each run, adding 1,125 correctly highlighted pixels and 328 background pixels. Mean structural Dice per damaged photo rose to 78.75% and 79.45%. Both runs still had one complete physical miss and one false alarm. Logical Dice stayed at 91.99% and combined Dice reached 91.89% and 91.90%. The other four products were unchanged.

The experimental pipeline now passes 13 of 15 pooled targets. The margin depends heavily on photo 049, where the revised mask covers 1,131 marked pixels out of 1,155 predicted. Restoring just its previous prediction reduces structural Dice to 84.27% and 84.52%. The two upstream seeds use the same deterministic correction. This is a retrospective result, and neither threshold stability nor generalization has been established.

## Verification

Run `python -m normal_parts.site_border_check "${roots[@]}"` with all five product directories and then `python -m normal_parts.site_border_results`. A separate fit on healthy pushpin images matched all 620 decisions across both upstream runs. It used placeholders for unchanged masks and recounted overlap and area for the replacements. The structural pixel totals below include false alarms on healthy photos.

| Seed | Marked pixels | Predicted pixels | Intersection |
|---|---:|---:|---:|
| 42 | 32,867 | 32,075 | 27,637 |
| 7 | 32,867 | 32,664 | 27,965 |

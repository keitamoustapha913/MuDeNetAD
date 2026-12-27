# Refining the outlines of unfamiliar objects

The [length check](SITE_LENGTH.md) left several large errors on objects outside the expected inventory. A convex outline around two joined parts, for example, filled the gaps between them in photo 068. The reverse happened in 057 where much of the ridged outer surface was missing.

We refit the [outline network](MOBILE_POLISH.md) on corrupted shapes extracted from normal photographs. A second estimate uses GrabCut with foreground seeds where the four-view average neural logit exceeds 2 inside the original warning. Pixels far beyond the warning provide background examples.

The source of the warning matters. Keep the coarse insertion masks unchanged. Grow a convex insertion outline only when the network and the seeded segmentation both predict a larger region. For unexplained texture, retain the previous colour and size checks, allowing the seeded estimate to shrink a mask when the previous rule would leave it unchanged. These choices were informed by benchmark errors.

| Screw-bag structural Dice | Seed 42 | Seed 7 |
|---|---:|---:|
| Before | 80.89% | 80.16% |
| Neural estimate alone | 80.12% | 79.28% |
| Colour alone | 79.69% | 79.41% |
| Neural foreground seeds alone | 80.81% | 79.94% |
| Previous outline rule | 80.89% | 80.33% |
| Source-dependent refinement | **81.66%** | **80.91%** |

Mean Dice per damaged bag rose from 71.10% and 71.36% to 71.60% and 71.87%. Logical scores, false alarms and complete misses stayed unchanged. The method cannot discover defects in empty masks.

For live use, pass the surviving proposal and its source to `normal_parts.site_polish.refine`. The archive infers sources from equal areas. All 15 and 18 candidates reproduced the earlier intersection and area counts, which cannot establish exact mask identity. Run `python -m normal_parts.site_polish_results` for the comparisons and `python -m normal_parts.site_polish_check BAG_ROOT` to refit and verify the contour records. Only the mobile route uses this step.

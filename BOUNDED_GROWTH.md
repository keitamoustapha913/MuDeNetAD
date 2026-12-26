# Where should a warning stop?

A [diagnostic calculation](RIM_SCAN.md) shows that the shared inspector cannot reach 85% structural Dice on screw bags by recovering complete misses alone. We tested whether nearby color boundaries help correct partial predictions.

We started with the existing mobile warnings, before the blocked-opening fallback. For each reasonably compact warning, GrabCut fits local color distributions to the proposed region and its surroundings. We keep the original warning. If any pixel of a connected addition reaches the outside margin of the search band, we reject that whole addition. An edge that continues to the limit of our search could be a neighboring object. The three search widths, one-pixel tolerance, crop and size rules are manually selected.

## Paired mask comparison

We verified both cached inspectors against the saved pixel counts on 341 photos each. Both comparisons keep the blocked-opening fallback unchanged on photos with no prior warning. We independently regenerated the color expansions during the second experiment and checked their counts against the first.

| Policy | Structural Dice at 42 | Structural Dice at 7 |
|---|---:|---:|
| Original | 72.50% | 75.69% |
| Replace the outline within seven pixels | 70.42% | 74.71% |
| Allow any growth within seven pixels | 73.28% | 75.49% |
| Reject additions reaching the margin, three pixels | 72.58% | 75.75% |
| Reject additions reaching the margin, seven pixels | 72.96% | 76.12% |
| Reject additions reaching the margin, fourteen pixels | 73.04% | 75.34% |
| Require agreement between seven and fourteen pixels | 72.96% | 76.12% |

We selected the seven-pixel rule for complete retraining. The wider confirmation check had similar scores and required a second segmentation. Mean Dice per damaged photo rose from 60.52% to 60.90% and from 66.02% to 66.41%. The 95% paired bootstrap intervals for the pooled gains were +0.21 to +0.72 and +0.18 to +0.72 percentage points. The intervals resample complete photos within the good and damaged groups 5,000 times. They do not account for choosing settings on this benchmark or variability from new training starts.

## Reproduction

Use the screw-bag root, the [verified cache](LOCAL_BREAK.md) and separate directories. Repeat each stage at starts 42 and 7. Group the first pair of reports by seed in `normal_parts_outline_edges.json.xz` before the second stage, then the second pair in `normal_parts_bounded_growth.json.xz`.

```sh
python -m normal_parts.outline_edges ROOT CACHE SEED FIRST/SEED.json.xz
python -m normal_parts.bounded_growth ROOT CACHE SEED SECOND/SEED.json.xz
python -m normal_parts.outline_edge_results
python -m normal_parts.repeated_inspector_check SEED ROOT OUTPUT --closed-edges
python -m unittest tests.test_bounded_growth
```

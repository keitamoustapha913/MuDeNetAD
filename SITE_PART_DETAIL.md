# Checking fine detail on moving connector housings

The [fine detail network](SITE_FINE_TRANSFER.md) raised no alarms on any connector when it used fixed image coordinates. At a single pixel, normal movement can replace plastic with wire or background. Once all these appearances fall within the healthy range, damage can go unnoticed.

## Learning on parts

The existing [registration procedure](SITE_ALIGNED_SUPPORT.md) discovers two facing supports, groups them by height, reflects one side and aligns each crop by translation and rotation. No connector coordinates are supplied. Each of three discovered groups provided 240 healthy training crops and 40 healthy validation crops per run.

We fit one copy of the same fine detail network per group using synthetic marks. Its score measures a change relative to nearby examples of the same aligned part. A peak alone can come from an isolated reflection or a crop boundary. We sum scores above 1.5 in each connected region, subtracting 1.5 and capping each pixel's contribution at one. The alarm limit is 1.2 times the larger of the 99.5th percentile of training photo maxima and the largest validation photo maximum. These are calibration scores on healthy photos already included in the final reference.

We extend a strong region through connected scores above 0.5 and map its outline back to the original photo. The shared inventory procedure runs this optional check on the paired support model only when the previous mask is empty. The alignment procedure, score cutoffs and choice of model type remain engineered. Benchmark feedback informed these choices.

## Which changes mattered?

These checks ran in isolation on the same connector photos. Each pair shows seeds 42 and 7. A correct overlap can be as small as one pixel. Mean structural Dice includes all 85 damaged photos.

| Method | Healthy alarms out of 119 | Structural overlaps out of 85 | Mean structural Dice |
|---|---:|---:|---:|
| Fixed image coordinates | 0 / 0 | 0 / 0 | 0 / 0% |
| Coarse crops with connected scoring | 0 / 0 | 4 / 18 | 1.694 / 9.866% |
| Aligned crops with individual peak alarms | 6 / 2 | 33 / 29 | 24.079 / 22.357% |
| Aligned crops with direct standardized detail | 1 / 0 | 25 / 25 | 14.228 / 13.673% |
| Aligned crops with connected neural scores | 0 / 0 | 27 / 29 | 20.629 / 22.631% |

Coarse crops kept the discovered location, reflection and height group but omitted fine registration. They recovered none of the ten previously missed structural defects. The direct control substitutes standardized detail strength for the network score. Its scale differs from the neural output. Trying outline cutoffs of 0.8, 1, 1.2 and 1.5 improved its best mean to 18.776% and 18.405%. The peak method found more damaged photos at seed 42 but flagged healthy connectors too.

## Fresh inventory evaluation

We compared all 312 predicted, annotated and overlapping pixel counts at each seed against the [previous results](site_aligned_support_counts.csv). Only these previously empty masks changed.

| Seed | Structural photo | Predicted | Annotated | Overlap | Dice |
|---|---|---:|---:|---:|---:|
| 42 | 012 | 1,140 | 1,272 | 705 | 58.46% |
| 42 | 013 | 2,251 | 1,572 | 1,149 | 60.11% |
| 42 | 017 | 1,426 | 2,228 | 699 | 38.26% |
| 7 | 012 | 1,401 | 1,272 | 779 | 58.29% |
| 7 | 013 | 1,761 | 1,572 | 975 | 58.51% |
| 7 | 017 | 1,520 | 2,228 | 690 | 36.82% |
| 7 | 019 | 1,246 | 1,166 | 407 | 33.75% |

| Connector measure | Seed 42 before → after | Seed 7 before → after |
|---|---:|---:|
| Structural misses | 10 → 7 | 10 → 6 |
| Mean structural Dice | 59.68 → 61.52% | 59.88 → 62.08% |
| Pooled structural Dice | 86.451 → 86.641% | 86.211 → 86.330% |
| Healthy alarms | 0 → 0 | 0 → 0 |

All logical counts stayed unchanged. The other four products retain the previous evaluations. Several remaining defects lie on wires outside the housing interior. The support check cannot reliably cover those locations. The two seeds share the same test photos.

## Reproduction

Use the [inventory command](SITE_INVENTORY_TOTALS.md#reproduction) with and without `--part-detail aligned` for the integrated comparison. Use `--part-detail coarse` to skip fine registration in this check. For the isolated controls run the following for each seed.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m normal_parts.site_part_detail_check splicing_connectors --seed 42
python -m normal_parts.site_fine_transfer splicing_connectors --seed 42
```

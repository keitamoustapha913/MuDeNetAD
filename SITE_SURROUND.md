# Can nearby patches predict what belongs in the middle?

Several missed breakfast-box defects sit on moving fruit. Looking farther from a fruit's center can reveal a cut, but it also exposes normal shadows and edges. The [previous reconstruction experiment](SITE_MANIFOLD.md) found fewer defects when we widened that search. We tested whether learning how much variation to expect from the surrounding material would help.

## What the network learns

The existing component detector learns landmarks on healthy photos. We choose between two fits by the separation of healthy landmarks from extra candidates. Only breakfast boxes qualified across the five products. The new stage gets the positions and scale from this detector.

Each 96 by 96 component crop provides a grid of 32 by 32 sample locations. At each location we measure brightness and two color channels in squares of width 3, 7 and 13 pixels. Eight neighbors at each scale provide a local average and the differences around that average. The network predicts how far the center should differ from the average and how uncertain each prediction is. Center summaries are training targets. The input excludes those summaries, though the smaller neighborhoods overlap the larger target areas.

We fit on alternate healthy training images, using samples within 13 grid cells of the center. Two networks average their scores after dividing squared errors by predicted variances and applying log(1 + error). We search within 11 cells using three smoothing widths. Each width must beat its own healthy validation maximum to trigger a proposal. We keep the connected region above 65% of the peak using the earlier projection method. A component must score at least as highly as the lower quartile of validation landmarks. We fill only empty predictions.

## How much did this help?

| Check | Newly overlapping damaged boxes, runs 42 / 7 | Additional healthy alarms |
|---|---:|---:|
| Neighbor average alone | 0 / 0 | 1 / 1 |
| Learned prediction without landmark confidence filter | 4 / 4 | 5 / 5 |
| Learned prediction with confidence filter | 3 / 4 | 0 / 0 |
| Repeat with different network starts and the same filter | 3 / 4 | 0 / 0 |

The average comparison removes both the predicted correction and the uncertainty estimate. It cannot separate their individual contributions. The two incoming runs share the primary networks trained with seeds 42 and 7. A separate pair trained with 13 and 31 recovered the same photos.

| Damaged box | Marked pixels | Predicted pixels | Overlap | Dice |
|---|---:|---:|---:|---:|
| 034 | 195 | 210 | 77 | 38.02% |
| 052 | 1,169 | 183 | 99 | 14.64% |
| 055 | 678 | 1,458 | 630 | 58.99% |
| 058 | 1,090 | 1,132 | 786 | 70.75% |

The first run already flagged 055. On 052 the new outline still misses most of the damage. A nonzero overlap alone is a weak measure of success.

Mean structural Dice per damaged box rose from 51.53% / 54.48% to 52.90% / 56.50%. Complete physical misses across five products fell from 37 / 32 to 34 / 28. No logical or healthy predictions changed. The results are retrospective. Benchmark failures influenced the neighborhood scales, confidence rule and search area. This experiment provides evidence on one eligible collection. Transfer to other products remains open.

## Reproduction

Pass the five extracted roots in this order. The first command repeats discovery, fitting and mask counting. The second audits archived counts against original annotation areas, including the earlier stages.

```bash
roots=(juice_bottle breakfast_box screw_bag pushpins splicing_connectors)
python -m normal_parts.site_surround_check "${roots[@]}"
python -m normal_parts.site_surround_results "${roots[@]}"
```

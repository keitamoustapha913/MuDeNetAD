# Which pieces are in the wrong compartment?

On breakfast box 047 the [previous inspection](SITE_CROWD.md) flagged 46,096 pixels in the first run. The annotation covers 10,393 pixels. Some cereal sits among the fruit. The detector recognized a problem but drew a much broader warning than necessary.

## Learning where each patch belongs

We use the same compartment discovery as the [shortage check](SITE_SHRINK.md). Only breakfast boxes had at least two recurring regions on these five collections. From every third healthy training photo, sample 160 patches in each region. The region containing a patch supplies its label. Two small neural networks learn to predict these labels from color, brightness and texture averaged at three scales. Neither network receives the patch coordinates as input.

For each patch we measure how unlikely its actual region looks to the classifier. We average these scores over a nine by nine neighborhood of samples. Each classifier learns how high the peak can be in each region across all healthy training and validation photos.

Both classifiers must exceed their own healthy limits in the same region. If they agree on more than one region, we keep the earlier prediction. That protects warnings about entire compartments being exchanged. We average the two maps, smooth over five by five samples and mark scores above 0.5. We only change existing warnings. The sampling, smoothing and agreement rules were selected during development.

A small patch of misplaced material can resemble a much larger shortage. We keep the original warning whenever the new outline covers more area than a circle with the [learned component radius](SITE_CROWD.md). This size check was added after trying another pair of classifiers. It leaves all four proposals from the first pair unchanged.

## Four revised outlines

| Box and defect type | Previous Dice, seeds 42 / 7 | New Dice | Overlap | Marked pixels | Predicted pixels |
|---|---:|---:|---:|---:|---:|
| 045 logical | 32.35% / 31.17% | 67.82% | 6,151 | 10,735 | 7,403 |
| 046 logical | 22.12% / 56.97% | 69.61% | 5,120 | 7,438 | 7,273 |
| 047 logical | 26.12% / 32.80% | 67.59% | 6,858 | 10,393 | 9,901 |
| 018 structural | 41.05% / 35.63% | 79.61% | 7,065 | 10,176 | 7,574 |

These are still partial outlines. On 047, 2,611 marked pixels lay outside the learned fruit region. The classifier can also react to an unfamiliar surface that looks more like another region. An alarm by itself cannot establish that material actually moved.

## What did agreement change?

Both upstream runs use the same pair of patch classifiers trained with seeds 42 and 7. The two columns therefore describe different incoming predictions with the same final review.

| Decision rule | Pooled logical Dice on boxes, 42 / 7 | Mean logical Dice per affected box, 42 / 7 |
|---|---:|---:|
| Keep earlier predictions | 89.65% / 89.64% | 85.48% / 86.00% |
| Either network can trigger | 88.47% / 88.42% | 83.52% / 83.57% |
| Require agreement | 90.07% / 90.00% | 86.98% / 87.01% |

| Alternate classifiers, seeds 13 and 31 | Pooled logical Dice on boxes, 42 / 7 | Mean logical Dice per affected box, 42 / 7 |
|---|---:|---:|
| Agreement alone | 88.14% / 88.08% | 84.72% / 84.77% |
| Agreement with size limit | 90.06% / 90.00% | 86.92% / 86.96% |

Both component detectors learned a 64-pixel radius, allowing up to 12,867 whole pixels. This kept the original warnings on 19 larger proposals from the alternate pair and retained the three spill corrections. The alternate pair also proposed changes on damaged boxes 014 and 018. The choice of training start still matters.

## Verification

The first command refits both pairs of patch classifiers and the component detectors and compares recorded intersections, areas and photo keys for each decision rule. The second merges proposals with previous archived counts and checks source annotations on all five collections. This is a retrospective evaluation. Earlier stages still need a fresh end-to-end rerun and blind validation.

```sh
python -m normal_parts.site_spill_check "$JUICE" "$BOX" "$BAG" "$PINS" "$CONNECTORS"
python -m normal_parts.site_spill_results "$JUICE" "$BOX" "$BAG" "$PINS" "$CONNECTORS"
```

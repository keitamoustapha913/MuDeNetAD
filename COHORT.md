# Does learning to spot shuffled patches transfer to real damage?

A single network trained on all five products might recognize a patch of fruit on a metal surface too easily. We tested whether harder comparisons help it learn subtle changes. Each network uses the same [normal surface regions](HABITAT.md), the same 24 patch measurements and the same genuine training batches. No product label enters the network.

## Three shared training exercises

Each batch includes 102 normal locations per product and a shuffled copy. The smaller two windows are exchanged together while the larger view stays fixed. We train for 1,500 batches. A averages starts 42 and 7. B averages 13 and 31.

- **Mixed** exchanges patches across the entire batch.
- **Within** exchanges patches only with other locations from the same collection.
- **Scaled** also centers and rescales features using that collection's normal training measurements. The network weights stay shared.

For the synthetic comparison, we sampled 128 locations per good validation image. We shifted the inner measurements by one row in the concatenated sample for each product. The score is the fraction of times the shifted patch scored above its genuine counterpart, with half credit for ties. For real image AUROC we compare the largest connected sum of positive scores on each defective image against that on every good test photo of the same product. The table averages the five product percentages equally.

| Training | Synthetic comparison A / B | Structural image AUROC A / B | Logical image AUROC A / B |
|---|---:|---:|---:|
| Mixed | 86.53 / 86.64 | 60.12 / 59.44 | 53.41 / 53.70 |
| Within | 87.86 / 88.10 | 59.26 / 60.47 | 54.75 / 53.77 |
| Scaled | 92.18 / 92.16 | 54.53 / 54.59 | 51.63 / 51.22 |

The scaled model did best on simulated exchanges and worst on real structural ranking. None of the three variants recovered another missed physical defect when used after the previous inspector. They added 5 / 6, 0 / 2 and 3 / 1 good-photo alarms respectively. These AUROCs measure the experimental patch networks alone.

## Does expanding coverage fix it?

The [coverage audit](COHORT_COVERAGE.md) found that one selected region could never reach 194 of 432 physical defects. Four groups reduce that number to six. We trained one shared pair across 20 groups, with 25 genuine samples per group per batch, normalization and exchanges within each group. We held the weights fixed and varied how many regions could trigger an alarm. Each region uses the earlier confirmation rule. Among qualifying regions we take the strongest sum relative to its normal validation limit.

| Groups evaluated | Physical photos with overlap A / B out of 432 | Good alarms A / B out of 575 |
|---|---:|---:|
| First | 6 / 5 | 0 / 1 |
| First two | 8 / 6 | 14 / 9 |
| First four | 28 / 27 | 16 / 11 |

All of those physical detections overlapped cases the full inspector had already found. The four-group network improved coverage but did not solve the mismatch between training and inspection. We excluded all shared variants from the retained detector.

## What improved the retained detector?

The coverage audit motivated an independent fit on the second-ranked surface of each collection. We reused the earlier product-specific network training recipe. With the original rule this added four and two false alarms. We examined cases where the new proposal was much larger than an earlier warning, including empty earlier predictions.

The selected rule requires the connected sum to exceed 1.5 times the largest normal validation sum, with the [existing peak confirmation](HABITAT.md). The proposed mask must cover more than four times as many pixels as the prior prediction. Across all five collections only two photos qualified in each run. Raising the area multiplier to six or the score multiplier to two gave the same selections.

Both photos show foreign objects on textured food. The initial network mask covered most of a small pale object but only part of a thin coil. To follow the object, estimate the usual color and covariance in a 15-pixel ring around the proposal. Calculate the Mahalanobis distance of each pixel from those colors with a diagonal regularizer of nine. Use Otsu's threshold within the proposal, with a minimum distance of 2.5. Keep the connected unusual region with the largest overlap with the proposal and expand by one pixel. This can follow a connected object beyond the selected inspection area. An empty trace preserves the previous prediction.

| Box | Previous Dice A / B | New Dice A / B | Marked pixels | New overlap A / B | New predicted area A / B |
|---|---:|---:|---:|---:|---:|
| 025 | 25.90% / 27.89% | 96.99% / 97.04% | 1,036 | 998 / 999 | 1,022 / 1,023 |
| 042 | 45.31% / 0.00% | 87.33% / 88.07% | 773 | 679 / 690 | 782 / 794 |

| Outline method | Mean structural Dice on all 90 damaged boxes A / B |
|---|---:|
| Previous inspector | 49.55% / 46.76% |
| Original second-region proposals | 49.63% / 47.25% |
| Fixed distance of 2.5 | 50.53% / 48.24% |
| Adaptive distance with minimum of 2.5 | 50.81% / 48.51% |

The second fit reproduced the proposal counts in both runs. No other predictions changed. The improvement depends on a hand-designed color rule and separate network weights for each product. The size comparison cannot determine whether a prior warning lies on the same object. Inspecting benchmark errors informed the selection rule and the outline settings. The results need independent testing.

## Reproduce

Run from the repository root in the vision environment. The first commands replay the stored evidence. The final commands regenerate it from all five collections.

```bash
python -m normal_parts.cohort_results
python -m normal_parts.multisurface_results
python -m normal_parts.cohort_outline_results
python -m normal_parts.five_product_audit
python -m unittest tests.test_cohort tests.test_cohort_coverage

roots=("$HOME/Downloads/juice_bottle" .artifacts/cross/{breakfast_box,screw_bag} .artifacts/five/{pushpins,splicing_connectors})
out=$(mktemp -d)
python -m normal_parts.cohort_check "$out" "${roots[@]}"
python -m normal_parts.cohort_second "$out" "${roots[@]}"
python -m normal_parts.cohort_results "$out"
python -m normal_parts.multisurface_check "$out" "${roots[@]}"
python -m normal_parts.multisurface_results "$out"
python -m normal_parts.cohort_outline_check "${roots[@]}"
python -m normal_parts.cohort_outline_results
python -m normal_parts.five_product_audit
```

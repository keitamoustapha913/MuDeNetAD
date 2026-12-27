# Is a whole part missing or is one end damaged?

After [recounting compact components](RECOUNT.md), two bags with a missing elongated component still contributed many wrong pixels. On 076 the detector extended an apparent short part and covered only 140 of 138,199 marked pixels. On 082 it marked nothing. A weak response from a second endpoint was also common on damaged parts, so a weak response alone could cause a very large false warning.

## A conservative check using two learned signals

The [endpoint model](MOBILE_EXTENT.md) proposes two parts. We reconsider a photo only when support for the second falls below the minimum on good validation photos. The [segmentation model](MOBILE_AGREEMENT.md) estimates how many pixels belong to elongated parts after excluding compact parts. The smallest such areas on the 60 validation bags were 4,357 and 4,519 pixels in runs A and B.

Suppose every pixel in the current defect warning represented missing material. Adding its area to the segmented area gives an upper bound on the size of their union, even if they overlap. If that sum still falls below the normal minimum, we replace the local warning with the estimated free space in the enclosure. The rule is engineered and assumes the local warning covers enough of any damaged material.

| Photo | Segmented pixels A / B | Earlier warning A / B | Decision |
|---|---:|---:|---|
| Logical 076 | 2,230 / 2,215 | 1,043 / 1,043 | Warn about missing inventory |
| Logical 082 | 3,585 / 3,382 | 0 / 0 | Warn about missing inventory |
| Physical 024 | 3,959 / 3,993 | 1,332 / 1,339 | Preserve local damage |
| Physical 056 | 4,317 / 4,036 | 588 / 628 | Preserve local damage |

## What changed?

| Screw-bag comparison, A / B | Pooled logical Dice | Mean logical Dice per photo | Pooled structural Dice |
|---|---:|---:|---:|
| After recount | 91.75% / 91.63% | 79.86% / 78.60% | 85.95% / 85.27% |
| Weak endpoint only, small prior warning | 92.82% / 92.70% | 81.26% / 80.00% | 25.58% / 17.95% |
| Also require low segmented area | 93.75% / 93.63% | 81.26% / 80.00% | 29.80% / 29.86% |
| Low segmented area and empty prior only | 92.77% / 92.65% | 80.56% / 79.31% | 85.95% / 85.27% |
| Include the earlier warning in the area bound | 93.75% / 93.63% | 81.26% / 80.0021% | 85.95% / 85.27% |

The low-area rule alone incorrectly expanded warnings on four damaged bags. The final rule only changed logical 076 and 082 in each run. Both changed masks are broad because a missing part could have been nearly anywhere inside the bag. The correction covers 132,712 and 135,383 marked pixels respectively. Only 082 was a complete miss before this step.

Across five products both runs now clear all 15 pooled thresholds and each product clears 80% mean logical Dice per anomalous photo. The second bag result clears that additional target by about 0.0021 percentage points. Neither this margin nor the use of two seeds proves robustness. We inspected test failures during development. A blind evaluation is still needed.

## Reproduction

The refit uses normal training and validation images. The replay compares recomputed areas to the archived segmentation for every eligible photo. It uses the earlier endpoint scores to identify weak responses. Only the mobile collections found in both previous experiments enter this check. On this benchmark that was the screw-bag collection. Other predictions carry forward unchanged.

```bash
out=$(mktemp -d)
for seed in 42 7
do
  python -m normal_parts.shortfall_check .artifacts/cross/screw_bag "$out" "$seed"
done
python -m normal_parts.shortfall_results "$out"
python -m normal_parts.five_product_audit
python -m unittest tests.test_shortfall tests.test_recount tests.test_five_product_audit
```

Omit the output directory from the results command to replay the committed counts.

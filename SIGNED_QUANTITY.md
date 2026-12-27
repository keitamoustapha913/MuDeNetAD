# Can a learned quantity distinguish missing and extra material?

The [conserved quantity experiment](CONSERVED.md) projected every warning onto a large region where a pattern could occur. That can help when a missing part could have been anywhere. It gives little guidance when an extra part is visible.

## Learning which direction means more

The sign of a learned linear combination is arbitrary. Negating the weights gives exactly the same normal variation. We set the sign so the distribution of deviations from each patch's normal average has a positive third moment. This treats rare, strong changes as evidence of presence. It assumes an object usually occupies a given location less often than the background does.

We use the same shared vocabulary and fine descriptors with early pooling as the earlier experiment. The base control keeps the strongest stable quantity. A second version trains a small neural network separately on each normal collection to adjust the amount contributed by each patch. Its loss penalizes variation in whole-image totals relative to variation in individual blocks and penalizes large adjustments to the original measurement. The same network operates at all positions within a photo. Training and thresholds use only normal examples.

## Interpreting a warning

- **Broad** covers the region where the quantity varied during normal training.
- **Signed** uses the broad region for a deficit. For a surplus it marks patches whose positive response is over two standard deviations above their normal mean.
- **Free** removes likely occupied patches from the broad deficit mask. It uses the same surplus mask.
- **Reverse** swaps the two signed projections to test whether the direction is meaningful.

The physical meaning of these directions is a hypothesis. A misplaced item, incorrect identity or lighting change can alter a total. A sign by itself cannot identify the cause. The synthetic unit test has exactly one mobile object on a blank grid and checks missing and doubled cases. The benchmark comparison uses the full set of 1,568 real images and never supplies expected counts or coordinates to the detector.

## Reproduction

The fitting command checks the previous broad-mask counts on every image before saving the new archive. The report can be run separately from the archive and verifies the stored controls again.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
roots=(.artifacts/cross/breakfast_box .artifacts/five/splicing_connectors .artifacts/five/pushpins .artifacts/cross/screw_bag ~/Downloads/juice_bottle)
python -m normal_parts.signed_quantity_check normal_parts_signed_quantity.xz "${roots[@]}"
python -m normal_parts.signed_quantity_results
python -m unittest tests.test_signed_quantity tests.test_conserved tests.test_fine_quantities
```

## Results across all five collections

Both refits reproduced the archived base warning counts exactly. The standalone experiment uses one quantity, no product routing and no inherited warnings. Each pair shows seeds 42 and 7.

| Version | Logical Dice | Mean logical Dice per photo | Logical misses | Structural Dice | Combined Dice |
|---|---:|---:|---:|---:|---:|
| Base broad | 25.68 / 26.06 | 13.20 / 13.92 | 321 / 326 | 6.48 / 5.93 | 23.55 / 24.16 |
| Base signed | 34.00 / 33.46 | 16.10 / 16.25 | 327 / 331 | 4.14 / 5.52 | 30.18 / 30.04 |
| Base free | 33.65 / 33.32 | 16.09 / 16.32 | 327 / 331 | 4.29 / 5.48 | 29.94 / 29.96 |
| Base reverse | 12.66 / 14.45 | 5.22 / 6.63 | 365 / 356 | 7.59 / 5.59 | 12.84 / 14.13 |
| Neural adjustment, signed | 33.98 / 33.46 | 16.05 / 16.25 | 328 / 331 | 4.28 / 5.52 | 30.30 / 30.04 |

The projection accounted for the improvement. The neural adjustment did not improve logical Dice. The broad and signed versions both flagged 37 / 44 of 575 good photographs. The narrower surplus prediction increases the number of logical cases with zero overlap.

| Product | Broad logical Dice | Signed logical Dice | Additional misses with signed projection |
|---|---:|---:|---:|
| Juice bottle | 31.58 / 33.35 | 31.51 / 31.13 | 0 / 1 |
| Breakfast box | 33.10 / 36.12 | 43.10 / 39.05 | 0 / 0 |
| Screw bag | 21.12 / 22.42 | 22.95 / 25.08 | 0 / 0 |
| Pushpins | 16.53 / 16.10 | 41.49 / 41.73 | 6 / 4 |
| Splicing connectors | 36.22 / 32.39 | 37.07 / 33.41 | 0 / 0 |

On screw bags, the 28 / 17 logical warnings interpreted as deficits had mean annotation areas of 66,826 / 100,124 pixels. The 12 / 13 interpreted as surpluses averaged 6,534 / 6,614 pixels. This supports a distinction in expected area among detected cases. It does not verify component counts or the meaning of every warning.

On pushpins the old broad masks covered about 174,000 pixels. Four cases lost coverage in both runs, including 062, 064, 065 and 078. Their actual marked areas ranged from 881 to 1,952 pixels. The smaller predictions still covered over 11,000 pixels on those cases but highlighted the wrong places. A useful next test is whether individual positions show missing evidence as well as added evidence when a total increases. The hybrid results remain unchanged.

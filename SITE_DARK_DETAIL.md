# Finding a small dark mark on a bright surface

The shared detector left connector 037 blank. The mark covers 133 pixels on a red housing. Dark details are common on healthy products too, including printed text, shadows and recesses. A first comparison of downsampled patches against their closest healthy neighbors flagged several healthy connectors. We tested whether learning to reconstruct healthy patches could help distinguish these cases.

## How the check works

The optional `--dark-detail` comparison follows the neural [pair review](SITE_PAIR_REVIEW.md). Every nonempty prediction passes through unchanged. We fit each collection independently using identical code, without product names, component coordinates or real defect examples.

1. Reduce the image by factors of 2, 4 and 8. At each scale keep up to 20 local peaks where the center is dark relative to its surroundings. High variation in the surrounding ring reduces the score.
2. Compare the mean center and ring colors with the three closest healthy training examples. For training scores we exclude every fifth image as a group, cycling through all five groups. Validation and inference use the entire training bank.
3. Train a small autoencoder to reconstruct each 11 by 11 color patch through 12 numbers. Measure the root mean square reconstruction error over the central three by three pixels. The center is visible during reconstruction.
4. The color score multiplies neighbor distance by local contrast, brightness drop and center darkness. The second score multiplies this by the square root of the reconstruction error. Each threshold is the highest corresponding score on healthy training and validation photos. Only the neighbor comparison uses held-out training folds.
5. For agreement, maximize the smaller of the two ratios to their thresholds at each patch. Both scores must exceed their limits at the same patch. Outline the connected dark region touching its center at original resolution using the midpoint between center and ring brightness.

Both scores share color information. The sampling, contrast weights, agreement rule and outlining are engineered. We inspected benchmark errors and tried alternative weights during development.

## Replay of 1,568 photographs

We refit the new stage for seeds 42 and 7. Earlier counts came from the pair review replay. A predicted area of zero uniquely specifies an empty incoming mask, so we could run the stage on every eligible photo and carry the other counts forward. The same three photos account for all changes in both runs.

| Option | Connector 037 | New healthy alarms |
|---|---|---|
| Color distance and contrast | 76 correct pixels of 92 predicted | Pushpins 004, 51 pixels |
| Add reconstruction weighting | 76 of 92 | Pushpins 024, 28 pixels |
| Require agreement | 76 of 92 | None |

The recovered outline scored 67.56% Dice. Both individual methods found it. The value of agreement here was avoiding the two different false alarms. There was no gain on breakfast boxes, bottles or bags. No logical prediction changed.

| With agreement | Seed 42 | Seed 7 |
|---|---:|---:|
| Connector structural misses | 10 → 9 | 9 → 8 |
| Mean structural Dice per damaged connector | 67.96% → 68.76% | 67.62% → 68.42% |
| Pooled connector structural Dice | 88.83% | 88.28% |
| Structural misses across all products | 31 → 30 | 33 → 32 |
| Mean Dice across 432 damaged photos | 72.00% → 72.15% | 71.67% → 71.83% |
| Pooled structural Dice across all products | 87.09% | 86.95% |
| Healthy alarms across 575 photos | 11 | 7 |

All 15 pooled targets still pass. This is one additional hit on the development benchmark. The two starts use the same test images. Generalization and a fresh end-to-end rerun remain unverified.

## Reproduction

```bash
python -m normal_parts.site_correspond_gate_check "$JUICE" "$BREAKFAST" "$BAGS" "$PINS" "$CONNECTORS" --dark-detail
python -m unittest tests.test_site_dark_detail tests.test_site_pair_review tests.test_reciprocal_verify
```

The expected SHA-256 digests of the sorted JSON count dictionaries for `dark_agreement` follow the [exposure verification](SITE_EXPOSURE.md#fresh-five-product-verification) convention.

| Seed | Replay digest |
|---|---|
| 42 | `94e5f1c68208b2f2b7d8e15adba761ca970d5effa93adedf7a7b99370bcbef48` |
| 7 | `072c9b7c7bd38f64bd6a4200e90a80b9a6d9359d225ef12a7190f8b561bfe94f` |

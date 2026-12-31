# Using healthy context to recover a missed tear

The [synthetic mark experiment](MARK_VARIATION.md) improved detection on similar simulations but introduced false alarms on healthy photos. We instead hide the center of a patch from a healthy photograph and ask the network to predict it. The network also predicts how much variation to expect. This step uses no artificial damage, defect annotations or manually entered component coordinates.

## What the network learns

1. Reuse the [contrast search](MARK_CONTRAST.md) in a material discovered from normal training photographs. It returns up to 24 locations per photo. The breakfast training set supplied 8,424 unmodified patches.
2. Divide each 33 by 21 patch into nonoverlapping cells of three by three pixels. Hide the central nine cells. The remaining 68 cells predict the mean and log variance of each hidden color channel. Training minimizes Gaussian negative log likelihood. A unit test changes every hidden pixel and checks that the visible input stays identical.
3. At inspection time, divide each squared prediction error by its learned variance. Average these values over the hidden cells and channels. This makes errors in predictable areas matter more.
4. On healthy validation photos record the second highest score per photo. A new photo must exceed the highest of these values at two separate locations. One extreme response on a healthy seam cannot by itself trigger a warning.
5. For a confirmed warning, retain locations exceeding the 90th percentile of those validation runner-up scores. Mark a disk of radius half the patch width around each retained location and clip to the learned material. Only previously empty masks can change.

The candidate search, choice of second score, support percentile and disk approximation are engineered. Test failures informed these decisions. The two locations can be on the same tear.

## Why require two locations?

Among 90 structural breakfast photos, the earlier fixed-arc classifier ranked a correct candidate first on 14 / 15 photos at seeds 42 / 7. Plain mean squared error from the new network did so on 18 / 15. Accounting for predicted uncertainty raised this to **32 / 29**. Only 46 photos contained any correct candidate in the search.

| Measurement | Seed 42 | Seed 7 |
|---|---:|---:|
| Largest single score on 62 healthy validation photos | 29.26 | 47.51 |
| Largest single score on structural 052 | 19.70 | 26.43 |
| Largest second score on healthy validation photos | 12.08 | 13.27 |
| Largest second score on 102 healthy test photos | 8.98 | 7.45 |
| Second score on structural 052 | 16.02 | 22.47 |

A single-score threshold missed the split orange at both seeds. The second score separated it from these healthy examples. At both seeds the two highest scores on 052 came from the same two centers, 16 pixels apart.

## Incremental impact

Only breakfast structural 052 changed after the empty-mask guard. The prediction covered 592 of 1,169 annotated pixels and highlighted 1,100 pixels in total. Both seeds achieved **52.18% Dice** on this previously missed image. The outline includes healthy pixels and misses part of the damage. It locates parts of both tears.

| Measurement | Previous | With recovery |
|---|---:|---:|
| Breakfast structural images with overlap | 81 / 81 | 82 / 82 |
| Breakfast mean structural Dice | 65.64% / 64.92% | 66.22% / 65.50% |
| Breakfast pooled structural Dice | 89.379% / 89.425% | 89.386% / 89.432% |
| Five-product structural mean Dice | 74.59% / 74.46% | 74.71% / 74.58% |
| Five-product images with overlap, out of 993 | 973 / 972 | 974 / 973 |

All 15 pooled thresholds held, all 561 logical cases retained overlap and the 575 healthy photos stayed clear. The replay uses earlier counts for unchanged stages. The isolated check measures proposed masks directly from photographs. A complete fresh run is a separate verification step.

## Limits and controls

After a quarter turn and retraining, seed 42 still located 052 with 472 correct pixels out of 1,417 predicted. Seed 7 missed it. Neither rotated model warned on the 102 healthy photos. The seed 42 isolated check also proposed a misplaced warning on photo 029. These are isolated results before the empty-mask guard. The recovery is sensitive to orientation and has only demonstrated a gain on one real photograph.

## Reproduction

Use the ordered roots and environment from [the setup notes](LIVE_INVENTORY.md). The [archived proposals](normal_parts_mark_prediction_results.json) include warnings suppressed by the guard. Use `--without-repeated-error` on the full command for the previous pipeline.

```bash
python -m normal_parts.mark_prediction_check "${roots[@]}"
python -m normal_parts.mark_prediction_check --control "${roots[1]}"
python -m normal_parts.mark_prediction_check --rotate "${roots[1]}"
for seed in 42 7
do
    python -m normal_parts.live_composition_check "$seed" "${roots[@]}"
done
```

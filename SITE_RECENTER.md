# Checking the hole and the rim separately

A warning over an entire circular part can mean very different things. On bag 071 the defect was inside the hole. On 033 only a short section of the rim was missing. On healthy bags 084 and 118 the detector highlighted a familiar part. The expected counts were already correct on both healthy bags.

## Checking the center

Use the [learned inventory](SITE_SURPLUS.md) to compare brightness profiles around the strongest centers. Search up to half the learned radius in either direction and select the profile closest to the healthy bank for each part. A bright reflection at the edge can reach into an off-center measurement. Require the 90th percentile of the inner brightness to exceed the healthy validation maximum both before and after this search. Highlight the opening using the learned inner radius at the original location.

A single disk warning can be cleared only when it matches a detected center, the brightness check is negative, and both sets of profiles look familiar and yield the expected neural count. The check without recentering cleared the warning on damaged bag 033. Moving the centers changed the predicted inventory there, so the second check kept the warning for further inspection. There is still a risk of fitting away real defects when searching for familiar profiles.

## Learning missing sections

The [earlier gap network](SITE_RIM_GAP.md) used contrast summaries. Here a circular convolutional network sees brightness at 32 radial positions in 128 directions. We take every fourth healthy training photo and simulate a gap by extending the interior appearance outwards through a random angle and depth. The network predicts which directions changed. We estimate the maximum single response and maximum sum of responses from healthy training samples and validation parts.

A high sum sometimes highlighted shadows on healthy metal. To initiate a new warning we require a peak above the healthy maximum. A high sum can also narrow an existing warning on the same part. Fill only the predicted directions between the learned rim boundaries. The synthetic changes, circular geometry, brightness rule, thresholds and restriction to empty masks or single disk warnings are engineered.

## Replay on 341 bags

Pairs show seeds 42 and 7. Structural Dice includes false positives on healthy photos.

| Decision | Structural Dice (%) | Mean per damaged photo (%) | Complete misses of 82 | Healthy alarms |
|---|---:|---:|---:|---:|
| [Previous](SITE_TERMINAL.md) | 76.07 / 74.71 | 66.31 / 66.20 | 10 / 10 | 13 / 14 |
| Check original centers only | 77.21 / 75.82 | 67.63 / 67.51 | 10 / 10 | 12 / 13 |
| Confirm after moving centers | 77.08 / 75.69 | 67.77 / 67.65 | 9 / 9 | 11 / 12 |
| Also use total rim response | 77.13 / 75.79 | 68.58 / 68.47 | 9 / 9 | 15 / 15 |
| Require a peak for new rim warnings | 77.44 / 76.05 | 69.54 / 69.42 | 8 / 8 | 11 / 12 |

The final version changed the same six predictions in each run. It cleared both healthy warnings and improved four damaged photos. Logical masks stayed identical. Removing healthy false positives also improved pooled logical Dice.

| Bag | Annotated pixels | Correct pixels before → after | Predicted pixels before → after |
|---|---:|---:|---:|
| 033 | 204 | 84 → 151 | 1,257 → 180 |
| 038 | 102 | 0 → 71 | 0 → 79 |
| 071 | 364 | 364 → 364 | 1,257 → 529 |
| 074 | 471 | 0 → 412 | 0 → 529 |

Retraining the new network reproduced its weights, calibration values and all four outputs on every bag for both seeds. The [five-product summary](FIVE_PRODUCT_PROGRESS.md) uses cached upstream predictions and archived counts for the other four products. Test errors informed development. A fresh end-to-end rerun and independent blind testing remain necessary.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m normal_parts.site_correspond_gate_check "$JUICE" "$BREAKFAST" "$BAGS" "$PINS" "$CONNECTORS" --recenter
python -m unittest tests.test_site_recenter
```

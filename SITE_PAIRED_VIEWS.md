# When can one part tell us what to expect at the other end?

A wire can still be visible after losing its usual color. A detector that relies on color may mark the entire space where it expected a wire. We can check that interpretation by training a second network to recognize the wire from brightness and texture alone.

Run `python -B -m normal_parts.site_inventory_route --paired-views ROOT ...` with the same five product directories as [the inventory experiment](SITE_PAIR_ACCOUNTING.md). The option includes the previous extra material review. The detector sees pixels from normal training and validation photographs when choosing which checks to run. The scoring code uses the annotations only to measure the returned masks.

## Choosing the inspection method

In a layout with two separated regions we measure where the narrow connection meets each region, relative to its center. Two small networks predict the offset at one end given the offset at the other. We require each to cut validation error by more than half compared with always predicting the training median. A constant offset cannot pass. This extends the [one-way prediction test](SITE_ATTACHMENT_OFFSETS.md). At seed 42 the connector errors were 21.1% and 20.7% of the respective baseline errors. The two bottle regions scored 59.9% and 52.2%. The other layouts lacked a qualifying gap.

## What changes in the mask

For a qualifying layout we reuse the [learned size and margin estimates](SITE_LINK_EDIT.md) and [paired damage models](SITE_PAIR_DAMAGE.md) at a 640-pixel long edge. The new path produces masks directly, including empty masks that clear an earlier alarm.

1. Predict the shape of one end using the other end and the connection's appearance.
2. Check continuity along the connection. Align the two ends and inspect each for missing surface color with a network trained on simulated damage.
3. Learn to recognize the connection in grayscale using color as a source of training labels. On normal validation images, measure the fraction of the gap covered by the longest connected prediction and the area of the largest detached patch. Require at least the fifth percentile of normal coverage. Require detached area to exceed both the largest normal example and the square of the typical connection width. A sufficiently long prediction can replace a broad missing-connection alarm. An unusually large detached patch takes priority.
4. Check for enlarged or additional parts and use aligned appearance to inspect images that still have no alarm.

The activation criterion, synthetic damage process, geometric checks and order of corrections are still engineered. This experiment tests whether a learned relationship can select a useful inspection method. It does not show that a single network learned all the rules. Development used feedback from benchmark errors.

## Why keep a size floor?

Only connectors qualified in both runs. We tested the validation maximum alone as the detached area limit. The largest detached regions in validation were 21 and 20 pixels. This let a 33-pixel speck override a useful 18,349-pixel prediction on a logical case in the first run. In the second run it also caused two healthy alarms. Structural Dice reached 84.383 / 84.181%. We restored the earlier area floor derived from the connection width, about 9.67 / 9.53 pixels. These thresholds apply to detached material only.

Pairs below give seeds 42 and 7. The previous comparison used a fixed minimum coverage of 80% in the grayscale check. Normal validation data set the new coverage requirement at 100% in both runs.

## Fresh verification

We refit both seeds from normal images and read all 312 test photos again through the new inspection function.

| Stage | Logical Dice (%) | Structural Dice (%) | Combined Dice (%) | Damaged images with overlap |
|---|---:|---:|---:|---:|
| Previous inventory route | 85.450 / 86.282 | 29.568 / 25.102 | 81.485 / 81.328 | 30 / 28 |
| Relative size | 95.386 / 95.327 | 19.936 / 20.345 | 90.958 / 91.010 | 18 / 15 |
| Continuity and surface | 95.432 / 95.373 | 57.511 / 57.802 | 92.885 / 92.843 | 58 / 58 |
| Grayscale | 95.432 / 95.373 | 79.313 / 79.576 | 94.608 / 94.562 | 62 / 62 |
| Complete | 95.492 / 95.432 | 85.133 / 85.352 | 94.940 / 94.895 | 72 / 72 |

Both runs overlapped all 108 logical cases and flagged none of the 119 good images. Of 259,765 damaged pixels, the detector overlapped 216,755 / 217,487 and predicted 249,452 / 249,857. Mean Dice per damaged photo was only 55.633 / 56.212%. Thirteen damaged photos had no overlap in each run.

The final predicted, annotated and overlapping pixel counts agreed on every photo with the earlier paired damage review run on the same size predictions. This comparison checks counts, not mask identity. The gain over the previous inventory route comes from selecting and integrating an existing specialist. The learned coverage threshold did not itself improve the final counts over that specialist.

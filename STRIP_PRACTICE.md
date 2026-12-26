# Learning local damage from aligned normal parts

Both [motif checks](MOTIF_GAP.md) missed the same seven damaged bags. In three of those images a short section of an elongated part looked different. The learned length pair was still within its normal range. Comparing the complete lengths cannot explain this type of damage.

We reused the two learned axes and adjusted their centerlines using visible material. Sampling additional pixels between the original columns preserves fine detail. The earlier alignment network returns a pair of components and a length for each. We only use pairs that match the two learned length modes within the existing tolerance. This admitted 237 and 239 test photos out of 341. Earlier predictions remain available on every photo.

## Comparing two training exercises

First we learned the dominant texture period from normal examples, roughly four pixels in the aligned view. A neural density model scored local brightness, color differences, contrast, gradients and correlations at offsets based on that period. We checked peak responses and three window sizes. At start 42 none of the three missed defects exceeded the validation limit. At start 7 the 31 by 15 window detected two but also exceeded the limit on six good photos. We excluded this model.

Next we trained a small convolutional network on aligned normal crops, alternating intact examples, simulated loss along an edge and local changes in surface texture and color. The generated mask supplies the training target. This lets the network see the edges as well as the center. We group connected positive predictions and require their summed score to exceed every eligible normal training and validation example. We project the strongest qualifying region back into the photograph only if the previous inspector was silent. Cropping, corruption patterns, routing and the score rule remain engineered choices.

## Separate training checks

We generated new exercises from 112 aligned components on 56 eligible validation photos at each start. The pooled overlap with synthetic edge losses was 91.15% and 92.42%. For texture changes it was 89.13% and 90.64%. Before applying the score limit the model also highlighted pixels on 14 and five intact crops. These controls check the practice task. They reuse the validation photos that set the limit.

| Earlier inspector | Local network start | Structural Dice | Complete misses | Good bags flagged |
|---|---:|---:|---:|---:|
| 42 | None | 79.25% | 11 | 5 |
| 42 | 42 | 79.91% | 8 | 5 |
| 42 | 13 | 79.07% | 9 | 7 |
| 42 | 31 | 79.89% | 8 | 5 |
| 7 | None | 81.38% | 7 | 6 |
| 7 | 7 | 82.00% | 4 | 6 |
| 7 | 13 | 81.74% | 4 | 7 |
| 7 | 31 | 81.98% | 4 | 6 |

The main fits recovered 336 and 395 of 585 marked pixels on 021, 663 and 693 of 805 on 022, and 782 and 747 of 1,018 on 034. Only these three photographs changed. Mean structural Dice per damaged photo reached 72.45% and 75.93%. The paired bootstrap intervals for pooled gains include zero. The extra starts reuse the alignment and earlier warnings, and one produced false alarms on both alignments. Benchmark failures guided the exercise and calibration choices.

## Reproduction

Use the two [motif predictions](MOTIF_GAP.md) as CACHE. For each main start S run `python -m normal_parts.strip_check ROOT CACHE S OUT.json.xz S 13 31` with a separate output file. Group the compressed reports by main start in `normal_parts_strip_practice.json.xz`. Use `python -m normal_parts.strip_progress` for the replay and `python -m unittest tests.test_strip_practice` for focused checks. Retrain the integrated detector with `python -m normal_parts.warning_cache ROOT S FINAL/S.bin.xz --strip-practice` and check both packed outputs with `python -m normal_parts.strip_progress --verify ROOT FINAL`.

## Integrated verification

After complete retraining we unpacked both sets of 341 predictions and recounted marked area, predicted area and intersection on each image. All 682 triples matched the replay. Logical Dice remained 96.60% and 96.32%, combined Dice reached 96.28% and 96.05%, and the two fits still missed the same four damaged photographs. This validates pixel counts on the development benchmark. Generalization and robustness to new training starts remain open.

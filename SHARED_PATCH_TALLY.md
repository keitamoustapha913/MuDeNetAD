# Can the model distinguish moving material from copying it?

The [patch matcher](SHARED_SITE_EXCHANGE.md) can explain an extra patch by using the same healthy example twice. Here we test a complementary idea. When two patches trade places, the total amount of each material stays the same. Copying one over another can change those totals.

## What is learned

The [network](normal_parts/shared_patch_tally.py) assigns each of the 576 patches a mixture of 16 learned appearance groups. It uses the same color, texture and neighborhood measurements as the matcher. There are no product names, part coordinates or anomaly annotations in training. Each product gets a separate model trained with the same procedure.

For each group we sum the weights across a photo. During training we compare the variation of these totals across healthy examples with the squared change caused by copying one block over another. The objective rewards groups that respond strongly to copying while staying consistent across healthy images. A small entropy term encourages use of multiple groups. The initial random network is the control. Both use the same reference photos to learn the typical totals and their spread.

The photo score adds up squared differences from the expected totals in units of normal variation. Moving whole descriptors preserves the score by construction. The experiment tests whether learning makes copies stand out more clearly. It cannot prove the network can track objects, count screws, or detect all misplaced parts. Copying identical material produces no count change.

## Controlled comparison

On each healthy validation photo we select eight pairs of disjoint squares per size. Each pair produces a swap and a copy at the same two sites. We edit descriptors after neighborhood features are computed. This isolates changes in composition from seam artifacts. Real movement can also change the surrounding texture. The 2, 4 and 6 cell widths are the same sizes used for synthetic training. Repeated edits of one photo are correlated.

The [evaluation](normal_parts/shared_patch_tally_report.py) verifies every swap score against the original. It compares copies and swaps directly and also reports alarms above the 95th percentile of scores from 64 separate healthy training photos. An alarm on a swap also occurs on the corresponding unedited photo.

There were 2,440 paired trials per size from 305 validation photos. Counts show seeds 42 and 7. A higher score does not necessarily mean an alarm.

| Block width | Copy scored higher, initial | Copy scored higher, trained | Copy alarms, trained | Swap alarms, trained |
|---|---:|---:|---:|---:|
| 2 | 1,319 / 1,314 | 1,412 / 1,505 | 577 / 546 | 392 / 304 |
| 4 | 1,507 / 1,478 | 1,763 / 1,881 | 1,115 / 1,143 | 392 / 304 |
| 6 | 1,692 / 1,643 | 1,976 / 2,081 | 1,556 / 1,588 | 392 / 304 |

Training improved the paired comparison at all three scales. For six-cell blocks, the trained model raised an alarm and placed the highest contribution in the copied region on 1,186 / 1,310 trials. For two-cell blocks those counts fell to 239 / 227. The same swap alarms recur at every scale because every swap preserves the total score.

## Localization on real photos

To draw a map, we compare each site's group weights to its healthy mean. We highlight patches that contribute positively to the unusual totals. For example, a patch gets credit if it contains more than expected of a group that is also excessive across the photo. The signed contributions sum to the photo score before clipping. We normalize positive contributions by their mean on the calibration photos and average over three-by-three neighborhoods.

The experiment uses the [same photo partitions as patch matching](SHARED_SITE_EXCHANGE.md). It checks each matching baseline against the archived report. The initial and stable methods apply the usual [patch and photo thresholds](SHARED_WITNESS.md). The total variant replaces only the photo decision with the inventory alarm above. The fallback runs the patch-based decision on photos left silent by the matcher, preserving every existing prediction.

| Check | Logical touches of 561 | Physical touches of 432 | Healthy alarms of 575 |
|---|---:|---:|---:|
| Matcher | 221 / 224 | 167 / 172 | 68 / 70 |
| Initial | 173 / 190 | 137 / 132 | 126 / 120 |
| Stable | 268 / 253 | 102 / 81 | 101 / 102 |
| Stable with total alarm | 285 / 247 | 109 / 102 | 136 / 141 |
| Matcher then initial | 285 / 297 | 213 / 220 | 174 / 171 |
| Matcher then stable | 337 / 339 | 197 / 195 | 154 / 154 |

| Matcher then stable | Logical Dice | Structural Dice | Combined Dice |
|---|---:|---:|---:|
| Juice bottle | 50.86 / 52.05% | 24.89 / 25.98% | 48.43 / 49.85% |
| Breakfast box | 50.86 / 53.00% | 30.34 / 31.73% | 46.86 / 48.66% |
| Screw bag | 5.63 / 14.13% | 4.35 / 2.26% | 5.57 / 12.25% |
| Pushpins | 21.94 / 23.59% | 0.46 / 0.52% | 16.77 / 17.73% |
| Splicing connectors | 25.52 / 26.39% | 9.04 / 8.21% | 24.96 / 25.19% |

The trained fallback reached 116 / 115 additional logical defects compared with the matcher alone. It also added 86 / 84 healthy alarms. Structural Dice fell for every product in both runs. The shared inspector stays unchanged. A useful next test is to separate count evidence from outline prediction, assessing count warnings at matched healthy alarm rates before applying them to localization.

## Reproduction

The [report](shared_patch_tally_results.txt) uses the [audit columns](SHARED_WITNESS_AUDIT.md#reproduction). Probe rows give block width, paired trials, swap alarms, copy alarms, copies scoring higher than swaps by more than 1e-8, and copy alarms whose largest unsmoothed contribution falls inside the overwritten block. Counts of real photos touched require at least one correct pixel. Both training seeds use the same previously examined benchmark.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .artifacts/vision/bin/python -B -m normal_parts.shared_patch_tally_report \
  ~/Downloads/juice_bottle .artifacts/cross/{breakfast_box,screw_bag} \
  .artifacts/five/{pushpins,splicing_connectors} | diff -u shared_patch_tally_results.txt -
```

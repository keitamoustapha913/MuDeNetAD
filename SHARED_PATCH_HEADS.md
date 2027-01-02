# Do separate predictions for copied material and surface damage help?

The [alarm comparison](SHARED_TALLY_GATE.md) found that learned totals improved logical ranking, while the initial random grouping often ranked physical defects better. We tested whether a network could learn which kind of evidence to use from examples created only from healthy photos.

## What changes during training

The [simulation](normal_parts/shared_patch_heads.py) works on a 24 by 24 grid of color and texture measurements. Each of the first 64 healthy training photos supplies three pairs of edited examples. Both edits in a pair affect exactly the same square, with widths of 2, 4 and 6 cells.

* A copy replaces a block with measurements from a disjoint block of the same photo. It can put a perfectly familiar material in the wrong place.
* A surface edit shifts the three color means and three texture measurements, with independent Gaussian shifts shared across the square. Their standard deviations are 20 for color and 8 for texture. Values are clipped to the range 0 to 255.

We recompute neighborhood features after editing. The simulator marks the destination even if a copy barely changes its appearance. These are artificial edits to patch measurements. They do not model every real failure, such as a missing screw or a hairline scratch.

The [experiment](normal_parts/shared_patch_heads_report.py) uses the same procedure with separate training on each product. Each cell has 16 measurements. These include the twelve squared errors of the [learned patch matcher](SHARED_SITE_EXCHANGE.md) after whitening, whether the match came from elsewhere, how unexpected the location is, the local contribution to the [tally](SHARED_PATCH_TALLY.md), and the overall tally deviation. We normalize measurements by healthy averages, apply log(1 + value), and append averages over three-by-three and seven-by-seven neighborhoods.

The two classifiers use the same 48 input features and a hidden layer of 32 units. Half the sampled cells are unchanged and each edit supplies a quarter. The **binary** model learns one combined defect label. The **separate** model learns three labels including unchanged. The two defect scores share a hidden layer. Neither network receives the real defect type.

For each defect score we take the square root of the predicted odds against unchanged, with the log of this result clipped to ±12. **Stronger** keeps the larger of the two scores at each site. **Combined** uses their Euclidean norm. We also evaluate each output alone. All scores pass through the same [healthy scaling and decision procedure](SHARED_TALLY_GATE.md). The first 32 calibration photos supply the mean input measurements and error covariance. The next 32 scale the output maps. Only unedited validation images set the final alarm and outline limits.

## Can the network tell the artificial edits apart?

Each pair shows seeds 42 and 7. We edited 305 healthy validation photos at three sizes for 915 trials per edit type. The three trials from one photo are related.

| Edit | Binary peak inside edit | Separate peak inside edit | Separate peak inside edit and type correct |
|---|---:|---:|---:|
| Copied material | 750 / 750 | 747 / 739 | 728 / 707 |
| Changed appearance | 783 / 786 | 780 / 794 | 696 / 726 |

The separate outputs often recognized which edit we made. They did not consistently improve the peak location over the binary classifier. This exercise cannot establish that the outputs recognize real logical and physical defect types.

## Do they highlight real defects?

A touch needs one correctly highlighted pixel. The final two columns measure touches at a common allowance of up to 5% of healthy test photos per product, using test labels for ranking diagnostics only.

| Method | Logical of 561 | Physical of 432 | Healthy alarms of 575 | Ranked logical | Ranked physical |
|---|---:|---:|---:|---:|---:|
| Previous match score | 202 / 202 | 129 / 132 | 37 / 36 | 196 / 196 | 125 / 124 |
| Binary | 186 / 175 | 97 / 92 | 31 / 26 | 183 / 179 | 95 / 97 |
| Copy alone | 200 / 192 | 102 / 106 | 36 / 40 | 191 / 184 | 107 / 106 |
| Damage alone | 161 / 175 | 99 / 99 | 40 / 46 | 167 / 169 | 97 / 94 |
| Stronger | 198 / 192 | 116 / 118 | 49 / 46 | 190 / 185 | 117 / 109 |
| Combined | 195 / 193 | 117 / 116 | 49 / 44 | 188 / 182 | 117 / 107 |

The stronger output improved on binary at the common allowance in both runs. The previous matcher still reached more defects in both categories. It remains the better control.

| Stronger output | Logical Dice | Structural Dice | Combined Dice |
|---|---:|---:|---:|
| Juice bottle | 51.20 / 58.48% | 51.12 / 55.42% | 51.22 / 58.14% |
| Breakfast box | 48.10 / 49.86% | 4.01 / 4.01% | 39.73 / 41.56% |
| Screw bag | 0.38 / 0.47% | 11.93 / 10.93% | 0.98 / 1.02% |
| Pushpins | 1.19 / 1.10% | 1.26 / 1.42% | 1.25 / 1.26% |
| Splicing connectors | 35.38 / 28.38% | 13.68 / 21.07% | 34.00 / 28.20% |

## Where are the misses?

The strongest calibrated patch touched 157 / 163 real physical defects before thresholding, ahead of the matcher's 151 / 147. However, the proposed outline touched only 175 / 172 compared with 246 / 246 for matching. Peak placement and passing a fixed score cutoff measure different things.

On damaged breakfast boxes, the stronger output put the peak on the defect in 37 / 36 of 90 photos, close to the matcher's 39 / 38. Only 13 / 13 proposed outlines overlapped the damage and 11 / 11 survived the photo alarm. The matcher proposed 63 / 64 overlapping outlines. The next comparison should keep the learned scores fixed and test how to draw the outline and select photos independently. The main inspector stays unchanged.

## Reproduction

The [full report](shared_patch_heads_results.txt) uses the same [audit columns](SHARED_WITNESS_AUDIT.md#reproduction) and [ranking diagnostic](SHARED_TALLY_GATE.md#separating-ranking-quality-from-threshold-choice) as before. Probe rows give the edit type (1 copy, 2 surface), number of simulations, highest raw score inside the edited region, and how often that peak also had the correct type. The binary classifier cannot predict a type. The validation probes use a separate random draw and no alarm threshold. The test benchmark has guided development and is retrospective.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .artifacts/vision/bin/python -B -m normal_parts.shared_patch_heads_report \
  ~/Downloads/juice_bottle .artifacts/cross/{breakfast_box,screw_bag} \
  .artifacts/five/{pushpins,splicing_connectors} | diff -u shared_patch_heads_results.txt -
```

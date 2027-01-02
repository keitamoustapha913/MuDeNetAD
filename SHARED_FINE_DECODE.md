# Do high-resolution image details improve the outline?

The [grid audit](SHARED_PATCH_CONTOUR.md#what-is-the-best-possible-result-with-whole-grid-cells) showed that a mask restricted to 24 by 24 cells cannot reach the structural target on three products. This experiment trains a decoder that can draw inside those cells. The [same decoder design](normal_parts/shared_fine_decode.py) is trained separately for each collection. It receives no product names, component coordinates or real anomaly annotations.

## Training

We retain the [two-output patch model](SHARED_PATCH_HEADS.md) and its healthy calibration. The stronger score at each location supplies a coarse map. We interpolate the logarithm of this map to 192 by 192 and give the decoder that value and its difference from the photo's maximum. The coarse network stays frozen during decoder training.

The first 64 healthy training photos estimate normal appearance at each fine location. Each site has seven measurements. We use brightness, two color differences, and the brightness residual and standard deviation at two neighborhood sizes. We divide differences from normal by the healthy standard deviation with a floor of three intensity levels, square them and take log(1 + value). We also supply averages over 5 by 5 and 15 by 15 neighborhoods, for 21 detail inputs.

The next 128 healthy training photos each supply one synthetic defect. We copy material from a shifted version of the same photo or change brightness and color inside a random ellipse. These edits are applied to the image before computing both the coarse context and the fine measurements. The target is the ellipse footprint after area resizing and a half-coverage cutoff. A copied patch can have very little visible effect. The ellipses are simulated defects, independent of product geometry.

For each edited photo we sample 256 locations inside and 768 outside, with replacement. A network with one hidden layer of 24 units learns to identify edited locations. The detail-only control uses the same sampling, initialization and optimization with both context inputs set to zero during training and inference. It still uses location-dependent healthy statistics.

## Comparisons

The [evaluation](normal_parts/shared_fine_decode_report.py) separates three decisions.

* **Image evidence.** Detail uses only fine features. Joint uses fine features and the frozen coarse predictions.
* **Output resolution.** Joint draws at 192 by 192. Joint small averages those same logits in disjoint 8 by 8 blocks to produce 24 by 24. Both apply a zero logit cutoff and use the identical photo decision. This isolates output resolution for a given fit.
* **Photo decision.** Each decoder averages its 16 highest logits and uses the [healthy validation rank rule](SHARED_TALLY_GATE.md). Prior variants instead reuse the earlier peak alarm. Peak fixed reproduces the earlier coarse mask. A passed alarm can still yield an empty mask, especially after averaging. Healthy alarms below count nonempty masks.

All masks are resized to the usual evaluation dimensions with nearest-neighbor sampling. Each touch needs just one correctly highlighted pixel. The test images have informed development, so this is a retrospective assessment.

## Results across 1,568 photos

Pairs give seeds 42 and 7. The first four comparisons reuse the same coarse photo decision. The remaining three use the decoder's own decision.

| Method | Logical touches of 561 | Physical touches of 432 | Healthy alarms of 575 |
|---|---:|---:|---:|
| Peak fixed | 198 / 192 | 116 / 118 | 49 / 46 |
| Detail prior | 209 / 207 | 150 / 152 | 49 / 46 |
| Small prior | 199 / 195 | 131 / 132 | 49 / 45 |
| Joint prior | 206 / 201 | 138 / 140 | 49 / 46 |
| Detail | 109 / 106 | 64 / 74 | 29 / 33 |
| Joint small | 148 / 165 | 103 / 105 | 22 / 33 |
| Joint | 152 / 172 | 106 / 112 | 22 / 33 |

### What changed when only the output resolution changed?

With the earlier alarm, the fine joint masks reached seven and eight more damaged photos in aggregate than the block averages of those same predictions. With the decoder's alarm, that difference was three and seven. The table shows the much smaller effect on pooled structural Dice.

| Structural Dice with the earlier alarm | Detail only | Joint at 24 | Joint at 192 |
|---|---:|---:|---:|
| Juice bottle | 21.678 / 22.616% | 54.897 / 53.603% | 54.849 / 53.480% |
| Breakfast box | 9.096 / 10.563% | 10.808 / 13.617% | 10.826 / 13.456% |
| Screw bag | 12.041 / 12.434% | 13.887 / 13.998% | 13.960 / 13.605% |
| Pushpins | 1.444 / 1.623% | 0.813 / 0.956% | 0.836 / 1.008% |
| Splicing connectors | 13.417 / 16.181% | 13.976 / 19.693% | 13.404 / 19.197% |

Every absolute change between the two joint resolutions was below 0.6 percentage points. The finer grid raises the theoretical ceiling, but the network rarely uses that extra detail to recover boundaries accurately. Coarse context made a much larger difference on juice bottles and reduced structural Dice on pushpins.

### What changes relative to the original prediction?

| Product | Earlier structural Dice | Joint prior logical Dice | Joint prior structural Dice | Joint prior combined Dice |
|---|---:|---:|---:|---:|
| Juice bottle | 51.12 / 55.42% | 57.59 / 60.06% | 54.85 / 53.48% | 57.42 / 59.58% |
| Breakfast box | 4.01 / 4.01% | 56.15 / 56.67% | 10.83 / 13.46% | 48.30 / 49.31% |
| Screw bag | 11.93 / 10.93% | 0.83 / 1.21% | 13.96 / 13.61% | 1.87 / 2.24% |
| Pushpins | 1.26 / 1.42% | 1.20 / 1.16% | 0.84 / 1.01% | 1.02 / 1.11% |
| Splicing connectors | 13.68 / 21.07% | 32.67 / 31.20% | 13.40 / 19.20% | 31.60 / 30.71% |

On pushpins the joint decoder touched more damaged photos than the original in both runs but scored lower. Small overlaps do not establish good localization. The next comparison should measure how many pixels are missed versus how much healthy material is highlighted, especially on small defects. The current decoder is experimental. The shared inspector stays unchanged.

## Reproduction

The [report](shared_fine_decode_results.txt) lists logical Dice, logical touches, structural Dice, physical touches, combined Dice, healthy alarms and mean structural Dice per damaged photo. The pooled scores include false positives on healthy photos.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .artifacts/vision/bin/python -B -m normal_parts.shared_fine_decode_report \
  ~/Downloads/juice_bottle .artifacts/cross/{breakfast_box,screw_bag} \
  .artifacts/five/{pushpins,splicing_connectors} | diff -u shared_fine_decode_results.txt -
```

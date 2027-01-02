# Can one network recognize a stain across five products?

The [compact recount](SHARED_PATCH_RECOUNT.md) corrected two broad warnings per run, but its inventory checks overlooked most physical damage. A stained component can still be present, have the right shape and occupy the right place. We tested a complementary question across all five collections. Does the color of a surface look familiar anywhere on this product?

## Why compare colors across locations?

The [earlier shared network](SHARED_PATCH_TRANSFER.md) compared a patch with healthy examples at the same position. Its strongest response touched a physical defect in only 102 / 100 of 432 damaged photos. Just 38 / 38 warnings touched the damage after calibration. Lowering the threshold alone would leave the ranking problem unresolved. A position on a bag can show metal in one healthy photo and empty packaging in another. Colors between those two appearances need not be normal.

## How the experiment works

1. Resize each photo to a long edge of 160 pixels. For each collection use the first 192 sorted healthy training photos to record observed colors. Keep three lists of familiar colors. One describes the whole image with 64 bins per color channel, another describes each of 16 equal tiles with 32 bins per channel, and the third records the two chroma channels of YCrCb across the image to reduce sensitivity to brightness.
2. Measure the distance to the nearest occupied color bin in each list. Compare individual pixels and averages over squares 5, 11 and 23 pixels wide. Apply a logarithm to the twelve measurements after adding one.
3. On 96 other healthy training photos per product, shift the color of a randomly chosen ellipse. Train a small shared neural network to distinguish edited pixels from intact pixels. A matched comparison copies material from another healthy photo of the same product using the same mask and sample positions. This holds the color features, training images, seeds, architecture and optimizer fixed. Copied material can look normal and clipping can hide a simulated tint.
4. For each target, also train on simulated tints from the other four products. The excluded product still supplies healthy reference colors and calibration images. The network receives no product names or supplied part positions.
5. For each method and collection require a peak above the maximum healthy validation response and zero. Grow neural predictions through connected positive scores. The three direct comparisons use the five-pixel averages and grow through values above half the healthy maximum.

The same 1,568 photos are evaluated for each method. A hit means at least one predicted pixel overlaps the annotation. Healthy alarms count any nonempty mask on the 575 healthy test images. The benchmark informed development, so this is a retrospective experiment. The main inspector and the separate inventory experiment are unchanged.

## Physical damage across five collections

Pairs show seeds 42 and 7. A peak is correct when the highest score lies inside the annotation, regardless of the alarm threshold. Mean Dice gives each of the 432 damaged photos equal weight and is calculated from the reported product means. Direct comparisons have no random training step.

| Method | Correct peaks | Hits | Healthy alarms | Mean Dice per damaged photo |
|---|---:|---:|---:|---:|
| Previous position comparison with simulated movement | 102 / 100 | 38 / 38 | 14 / 15 | 2.49 / 2.54% |
| Global color distance | 138 | 134 | 10 | 15.57% |
| Tile color distance | 170 | 117 | 12 | 14.63% |
| Chroma distance | 89 | 81 | 15 | 8.37% |
| Palette with simulated movement | 88 / 92 | 55 / 61 | 12 / 13 | 2.47 / 2.47% |
| Palette with simulated tints | 192 / 191 | 140 / 143 | 19 / 13 | 13.43 / 14.85% |
| Tints with target excluded from neural training | 195 / 192 | 142 / 142 | 17 / 11 | 13.59 / 14.42% |

Changing the training exercise alone from moving material to tinting it recovered 85 / 82 more hits in aggregate. The larger gain over the previous position comparison also changes the representation. Excluding the target from the neural updates produced similar aggregate results, with healthy examples of each target still needed to build its palette.

### Where does it help?

The table uses the shared tint network. Pooled Dice includes false positives on healthy photos.

| Product | Previous position hits | Tint hits | Tint pooled structural Dice | Tint healthy alarms |
|---|---:|---:|---:|---:|
| Juice bottle | 25 / 24 | 56 / 56 of 94 | 53.589 / 54.381% | 6 / 5 |
| Breakfast box | 3 / 3 | 6 / 9 of 90 | 4.979 / 5.641% | 0 / 0 |
| Screw bag | 3 / 4 | 22 / 26 of 82 | 30.447 / 31.429% | 2 / 2 |
| Pushpins | 5 / 5 | 28 / 26 of 81 | 7.365 / 9.708% | 11 / 6 |
| Splicing connectors | 2 / 2 | 28 / 26 of 85 | 38.265 / 37.753% | 0 / 0 |

The training exercise changes which defects the network can recognize. For breakfast boxes, moving material gave 33.583 / 30.878% pooled structural Dice with these same inputs. A tint model loses that advantage. In screw bags the tint network touched only 0 / 1 of 137 logical defects. Familiar colors are poor evidence about missing items or the wrong inventory.

### Separating detection from the outline

The network ranked defects first more often than direct global color distance, but its mean overlap was lower. On pushpins the direct method scored 23.012% pooled structural Dice. We therefore also multiplied the five-pixel global color distance by the softplus of the neural score before calibration. This rule uses the same connected half-maximum procedure as the direct color comparison. It is an exploratory combination chosen after inspecting the preceding results.

Weighting raised mean Dice per damaged photo to **15.85 / 16.09%**, slightly above direct color distance at 15.57%. It found 133 / 133 damaged products and flagged 11 / 11 healthy ones. On pushpins pooled structural Dice rose to 24.598 / 25.223%, but on connectors it fell to 22.276 / 22.520%. The small average gain over direct distance came with one fewer hit and one more healthy alarm per run.

The next limitation is visible on breakfast boxes. Even the strongest response of the tint network missed the defect in 59 / 58 of 90 damaged photos. Improving outline growth alone cannot fix those rankings. A useful comparison would learn texture changes within familiar colors and measure the extra hits on the same photos.

## Reproduction

The [complete report](shared_patch_palette_results.txt) covers logical, structural and combined results for 11 methods on each collection. The 105 rows from the initial evaluation matched the expanded comparison. All 135 rows from that comparison matched the final evaluation with weighting. Combined hits and correct peaks equal the corresponding logical and structural sums in all 55 method and product pairs.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MALLOC_ARENA_MAX=1 MALLOC_TRIM_THRESHOLD_=65536
.artifacts/vision/bin/python -B -m normal_parts.shared_patch_palette \
  ~/Downloads/juice_bottle .artifacts/cross/{breakfast_box,screw_bag} \
  .artifacts/five/{pushpins,splicing_connectors} | diff -u shared_patch_palette_results.txt -
.artifacts/vision/bin/python -B -m unittest tests.test_shared_patch_palette tests.test_shared_patch_extent
```

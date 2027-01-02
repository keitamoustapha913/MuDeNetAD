# Is a part missing, or has it lost its color?

The [hidden end experiment](SHARED_HIDDEN_END.md) predicted where a second part should be. The color detector saw only one end on 12 logical connector defects and five physical defects. On the damaged products, an end could still be present after losing most of its orange surface. Predicting a box from the opposite end discarded visible evidence about the damaged part's location.

## Learning to recognize the whole part

We repeat the same healthy pair search on all five collections. Only connectors qualify. We use 96 healthy training images and 60 healthy validation images for that collection.

1. Sample 256 pixels from the thick colored regions and 256 from distant background per training image. The background must be farther than four times the opening size from high-color pixels.
2. Remove color from the classifier input. Measure minimum, maximum, average and standard deviation of brightness in a square neighborhood at the discovered scale. Train a network with 24 hidden units to distinguish the two sets of samples. A linear classifier uses the same samples and measurements.
3. Remove thin connections from each predicted mask with a square opening of side twice the discovered scale minus one. Retain groups with area at least three times the squared scale. Require two groups on at least 90% of both healthy splits.
4. Learn the smallest fraction of strongly colored pixels in a healthy group. When there are two groups and exactly one falls below 80% of that minimum, highlight that group. When both detectors see just one group, use the earlier hidden part prediction method trained on the full texture regions. Other cases keep the previous prediction.

The network learns a texture distinction from approximate labels. The sampling rule, texture measurements, two-part assumption, thresholds and routing are engineered. This is a standalone experiment informed by benchmark failures.

## Results on 312 connector photos

Pairs show seeds 42 and 7. The neural classifier recovered two regions on 96 / 94 of 96 training photos and 60 / 59 of 60 validation photos. The linear classifier recovered both in every healthy example in these splits.

| Method | Logical Dice | Structural Dice | Combined Dice | Physical hits of 85 | Mean structural Dice per damaged photo |
|---|---:|---:|---:|---:|---:|
| Previous completion | 87.044 / 87.128% | 24.407 / 24.311% | 83.565 / 83.636% | 21 / 21 | 8.134 / 8.092% |
| Linear texture | 87.265 / 87.287% | 50.289 / 50.111% | 85.017 / 85.049% | 24 / 23 | 16.203 / 15.678% |
| Neural texture for damaged parts only | 87.044 / 87.128% | 54.732 / 54.052% | 85.043 / 85.087% | 22 / 22 | 16.389 / 16.228% |
| Neural texture for damage and completion | 87.265 / 87.303% | 54.732 / 54.052% | 85.263 / 85.264% | 22 / 22 | 16.389 / 16.228% |

All rows touched 84 of 108 logical defects and left all 119 healthy test photos unmarked. Learning full regions for missing parts raised mean logical Dice per photo from 52.982 / 53.253% to 54.385 / 54.476%.

**The improvement is mainly in the outlines.** The neural version changed pixel counts on 12 damaged photos per run but recovered only one new hit. The linear version found more individual defects. A hit requires just one correctly highlighted pixel. The neural model missed 63 damaged photos and remains well below the 85% structural target. Small defects on otherwise colorful parts may barely change the overall color fraction. A useful next test is to compare smaller regions within each part.

## Reproduction

The [report](shared_texture_body_results.txt) checks the earlier completion scores against the archive. It retains earlier results on the four collections that did not qualify. Recovered rows list training and validation pair counts, activation and the color fraction cutoff. Changed rows count photos with changed overlap or predicted area, new hits and lost hits relative to the exposure model. Method rows follow the [earlier column order](SHARED_THICK_PARTS.md#reproduce).

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .artifacts/vision/bin/python -B -m normal_parts.shared_texture_body_report \
  ~/Downloads/juice_bottle .artifacts/cross/{breakfast_box,screw_bag} \
  .artifacts/five/{pushpins,splicing_connectors} | diff -u shared_texture_body_results.txt -
```

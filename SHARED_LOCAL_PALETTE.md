# Can an ordinary color be unusual in one part of a product?

A color that belongs on a label may look unusual in the liquid above it. The [earlier color experiment](SHARED_PIGMENT.md) checked colors against a whole collection of healthy photos. This study asks how much the alarm changes when it also considers position.

## Controlled comparison

We ran one procedure on all five products without passing product names or part coordinates to the detector. Each product gets its own healthy reference and network. This tests a shared training procedure. It does not show that weights learned on one product transfer to another.

1. Divide the image into eight rows and eight columns. For each cell, remember colors seen there or one cell away, including diagonal neighbors. Use 32 levels per channel. The global control remembers colors seen anywhere.
2. For each pixel, measure the distance to the closest global color, the closest nearby color and the closest color that appeared at least ten times in a single nearby cell. A convolutional network receives these distances and differences from two local color averages.
3. Build the first reference from 48 healthy photos. Take eight random crops from each of the next 48. Blend in artificial colored marks and leave some crops clean. Train the [same network architecture](normal_parts/shared_pigment.py) to outline the artificial marks. Each crop keeps its original location in the photo.
4. Rebuild the reference using all 96 photos. Smooth each of the first two distances over five by five pixels. Set a separate alarm limit for each using its largest value across the healthy validation images.
5. Keep connected pieces of the network outline that touch a pixel above the chosen limit. Compare a global alarm, a local alarm and either alarm on exactly the same neural predictions. Two simpler controls follow connected distances above half the corresponding limit instead of using the network.

The grid, neighborhood, color bins, artificial edits and alarm rules are design choices. The local reference assumes reasonably steady camera positions. Benchmark feedback informed development. Training and calibration use healthy products only.

## Measurements

Pairs show training seeds 42 and 7. A hit means at least one correct pixel. Counts sum over the five products. Dice columns average the five product percentages equally, using the rounded scores in the report. Pooled scores include healthy false positives. Per-photo scores include every damaged photo, with zero for a miss.

| Alarm and outline | Physical hits of 432 | Healthy alarms of 575 | Pooled structural Dice | Mean structural Dice per photo |
|---|---:|---:|---:|---:|
| Global, direct | 89 | 12 | 11.36% | 8.92% |
| Local, direct | 137 | 7 | 15.33% | 13.78% |
| Global, neural | 88 / 88 | 11 / 11 | 16.14 / 15.59% | 11.45 / 11.15% |
| **Local, neural** | **136 / 136** | **5 / 5** | **20.23 / 19.52%** | **16.08 / 15.48%** |
| Either, neural | 138 / 138 | 15 / 15 | 20.12 / 19.47% | 16.05 / 15.50% |

| Product | Global neural hits | Local neural hits | Local neural structural Dice | Local healthy alarms |
|---|---:|---:|---:|---:|
| Juice bottle | 18 | 37 of 94 | 38.214 / 36.616% | 1 |
| Breakfast box | 10 | 22 of 90 | 2.634 / 2.526% | 0 |
| Screw bag | 15 | 21 of 82 | 17.724 / 17.794% | 1 |
| Pushpins | 28 | 26 of 81 | 33.698 / 32.672% | 1 |
| Splicing connectors | 17 | 30 of 85 | 8.903 / 7.991% | 2 |

The local alarm improved pooled structural Dice over the global alarm on every product in both neural runs. On pushpins it lost two hits while reducing healthy alarms from nine to one. Local alarms added one healthy bottle warning and two connector warnings. Accepting either alarm recovered two more damaged photos at the cost of ten more healthy warnings overall.

The network helped outline large bottle defects. The simpler local method scored better on pushpins in both runs. The earlier [transfer study](SHARED_PIGMENT.md) used different color bins, smoothing and training data. Its network alone achieved higher average pooled structural Dice at 20.77 / 20.33%, with fewer physical hits at 92 / 91. Only the within-study comparison isolates the alarm's use of location.

This standalone check still missed 296 damaged photos in each run and found no logical screw bag defects. Color gives little information about the count of otherwise normal objects. The [main inspector](FIVE_PRODUCT_PROGRESS.md) is unchanged. The next question is whether the extra warnings cover defects that shape and inventory checks miss.

## Reproduce

From the repository root with the five datasets unpacked, run

```bash
.artifacts/vision/bin/python -B -m normal_parts.shared_local_palette_report \
  ~/Downloads/juice_bottle .artifacts/cross/{breakfast_box,screw_bag} \
  .artifacts/five/{pushpins,splicing_connectors} | diff -u shared_local_palette.txt -
```

The [report](shared_local_palette.txt) lists product, seed, method, logical Dice, logical hits, structural Dice, physical hits, combined Dice, healthy alarms and mean structural Dice per damaged photo. Scores are percentages.

A second fit using the same seeds and a separate pixel recount against cached annotation masks reproduced all 50 rows.

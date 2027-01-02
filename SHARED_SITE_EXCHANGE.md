# Can the model recognize a patch somewhere else?

A screw can be in a different place in every healthy photo. Comparing it with the same spot in a reference photo can mean comparing metal with empty packaging. This experiment asks which other locations supply useful examples and whether a patch looks plausible at its observed location.

## What the model learns

The [classifier](normal_parts/shared_site_exchange.py) gets six measurements of color and texture from a square of the photo plus the same six averaged over its immediate neighborhood. It predicts which of 576 grid locations supplied that patch. The training label comes directly from the grid. The input contains no coordinates, product name or defect annotation. We train separately on each collection using the same procedure.

Two sites whose patches lead to similar distributions of predicted locations are candidates for exchanging examples. We average the predicted probabilities for each site across healthy training photos and compare the square roots of these profiles by Euclidean distance. For each query patch we select the closest reference descriptor, retaining the source site. Several patches can use the same reference. This tests matching appearance across positions. It cannot establish that two patches belong to the same physical object or enforce an inventory count.

The [evaluation](normal_parts/shared_site_exchange_report.py) reserves the last 128 sorted healthy training photos. The first 64 of these form the reference bank and the remaining 64 estimate normal matching errors. All preceding training photos fit the feature scaling and classifier. Healthy validation photos calibrate the [usual alarm and patch decisions](SHARED_WITNESS.md). No test masks enter training, matching or calibration.

| Method | Eligible reference sites per patch |
|---|---|
| Fixed | Same site only, 64 candidates |
| Near | Same site and four closest grid sites, 320 candidates |
| Random | Same site and four random alternatives, 320 candidates |
| Mean | Same site and four sites with closest average appearance, 320 candidates |
| Learned | Same site and four sites with most similar predicted location profiles, 320 candidates |

We score the differences directly and after [whitening](SHARED_WITNESS_AUDIT.md) to account for errors that normally occur together. **Address** measures how surprising the correct location is to the classifier, using the negative log probability standardized at each site with a standard deviation floor of 0.2. Only positive surprises count. **Joint** appends this score to the twelve whitened differences from learned matching. All variants use the same spatial averaging and healthy calibration procedure.

## Results

In seed 42 the neural matcher selected another site on 60% of healthy bottle patches, 57% for breakfast boxes, 73% for bags, 59% for pins and 78% for connectors. It reduced average healthy matching error compared with fixed positions on all five. Nearby sites produced lower error on bottles and connectors than the neural choices.

The first five rows below use whitened differences. Counts show seeds 42 and 7. A single number indicates identical counts.

| Method | Logical touches of 561 | Physical touches of 432 | Healthy alarms of 575 |
|---|---:|---:|---:|
| Fixed | 216 | 134 | 73 |
| Near | 208 | 174 | 76 |
| Random | 202 / 189 | 146 / 147 | 69 / 52 |
| Mean | 217 | 148 | 50 |
| Learned | 221 / 224 | 167 / 172 | 68 / 70 |
| Address | 259 / 248 | 161 / 153 | 161 / 139 |
| Joint | 228 / 232 | 155 / 152 | 86 / 74 |

Learned matching increased the number of logical and physical touches over fixed matching in both runs with fewer false alarms. Near found more physical defects and Mean raised fewer healthy alarms. Address alone gave the most logical touches but more than doubled the healthy alarms of learned matching in the first run.

| Learned matching with whitening | Logical Dice | Structural Dice | Combined Dice |
|---|---:|---:|---:|
| Juice bottle | 57.37 / 57.42% | 40.62 / 40.30% | 55.17 / 55.13% |
| Breakfast box | 54.13 / 53.32% | 33.80 / 32.17% | 49.86 / 48.84% |
| Screw bag | 1.61 / 1.38% | 9.04 / 9.30% | 2.42 / 2.24% |
| Pushpins | 10.38 / 10.13% | 0.85 / 0.83% | 5.46 / 5.26% |
| Splicing connectors | 21.78 / 21.90% | 14.32 / 13.42% | 22.22 / 22.12% |

The outlines remain poor. On pushpins, learned matching touched 49 / 50 damaged photos but structural Dice stayed below 1%. A coarse patch may extend far beyond a tiny defect. On screw bags, matches can reuse a normal example many times, so an extra part can look plausible everywhere. A next test should constrain reuse and measure whether the model can distinguish a moved part from a duplicated one on controlled examples. The main inspector is unchanged.

## Reproduction

The [saved report](shared_site_exchange_results.txt) gives mean squared matching error and fraction of matches from other locations on healthy validation images in each healthy row. The [audit format](SHARED_WITNESS_AUDIT.md#reproduction) applies to other rows. A touch needs just one correct pixel. This is a retrospective benchmark, with two training seeds using the same 1,568 evaluation photos.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .artifacts/vision/bin/python -B -m normal_parts.shared_site_exchange_report \
  ~/Downloads/juice_bottle .artifacts/cross/{breakfast_box,screw_bag} \
  .artifacts/five/{pushpins,splicing_connectors} | diff -u shared_site_exchange_results.txt -
```

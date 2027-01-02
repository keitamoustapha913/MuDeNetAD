# Can the other parts predict how much belongs here?

The [joint experiment](SHARED_PATCH_JOINT.md) missed 98 / 96 logical connector defects and 66 / 66 logical pushpin defects. These were the two largest gaps. An empty compartment and a compartment with two pins can have ordinary colors. A check on the total amount of material in each region can reveal the difference.

## Discover the regions

For each collection, take the first 96 healthy training photos and resize the long side to 320 pixels. Measure the difference between the strongest and weakest color channels at each pixel. Try eight cutoffs starting at the Otsu threshold. At each cutoff, find connected regions larger than 35% of the largest one in that image.

Require a recurring count of at least two in at least 90% of training photos. Also require a median smallest-to-largest area ratio of at least 0.7 among the matching photos. Take the most consistent count, breaking ties in favor of the lower cutoff. These selection rules are hand-designed.

Choose one matching photo at random. Match every other set of centers to its centers one-to-one by minimizing total squared distance. Replace the centers with their matched averages and repeat until stable or 20 iterations. Assign each pixel to the nearest learned center. This allows irregular layouts and requires no supplied row count, column count, divider positions or product name.

## Learn expectations

Measure the number of above-cutoff pixels in each region relative to its training average. Hide one measurement at a time and give the other measurements and the identity of the hidden region to a network with 32 hidden units. Fit it to predict the hidden amount on intact examples. Each product learns its own weights. Compare against three controls.

- **Average** always predicts the training mean for that region.
- **Others** predicts the mean relative amount in the remaining regions.
- **Shuffled** trains the same network with target photos shuffled to disrupt relationships.

Use the most extreme positive and negative errors across training and healthy validation photos as limits. A shortage marks the whole region. A surplus marks its colorful pixels. The report compares each method alone and with the previous surface detector as a fallback whenever the new mask is empty. All methods use the same calibration procedure.

## Which predictor worked?

Choose between the training average and the network by the lower mean absolute error on healthy validation examples. The procedure selected the same method in both runs. Only two of five collections met the discovery criteria. The other three retain their earlier predictions.

| Collection | Regions | Matching training photos | Average error | Network error, seeds 42 / 7 | Choice |
|---|---:|---:|---:|---:|---|
| Pushpins | 15 | 96 of 96 | 0.04809 | 0.04835 / 0.04869 | Average |
| Splicing connectors | 2 | 90 of 96 | 0.35968 | 0.02523 / 0.02510 | Network |

The connector network learned a useful relationship. Shuffling the targets increased error to 0.31838 / 0.35471. A simple comparison with the opposite side reached 0.02542 and gave identical aggregate defect scores to the network. The experiment establishes the value of the relationship but offers little evidence that the network is necessary.

For pushpins, one compartment can be normal even when the rest are empty. Inferring its contents from the remaining compartments can hide a widespread shortage. With no fallback, the average achieved **82.939%** pooled logical Dice in both runs with 78 of 91 hits and three healthy alarms. The network reached 57.668% in the first run. Restoring the surface fallback recovered 12 more logical hits per run at a cost in false alarms.

## What changed on test photos?

In the selected method, the connector check could highlight an entire side for a small difference. We also tested a bounded outline for regions predicted by the network. When at least half the minimum healthy amount remains, draw the bounding rectangle around the visible colored pixels within that region. Otherwise keep the full region. This refinement was motivated by benchmark errors.

| Product and method | Logical hits | Logical Dice | Physical hits | Structural Dice | Combined Dice | Healthy alarms |
|---|---:|---:|---:|---:|---:|---:|
| Pushpins, prior | 25 / 25 | 10.977 / 10.055% | 30 / 28 | 4.249 / 5.193% | 9.647 / 9.231% | 25 / 17 |
| Pushpins, selected with fallback | 90 / 90 | 79.795 / 80.557% | 35 / 33 | 4.986 / 5.951% | 71.596 / 73.542% | 26 / 20 |
| Connectors, prior | 10 / 12 | 17.728 / 20.697% | 28 / 27 | 29.307 / 30.010% | 19.391 / 22.210% | 2 / 3 |
| Connectors, selected with fallback | 28 / 30 | 18.604 / 20.649% | 47 / 46 | 11.376 / 11.418% | 16.520 / 17.953% | 3 / 4 |
| Connectors, bounded with fallback | 28 / 30 | 18.577 / 20.808% | 47 / 46 | 13.944 / 14.011% | 17.743 / 19.466% | 3 / 4 |

The two active categories gained 83 logical hits with no logical losses per run. Six new damaged pushpin hits came with one lost hit in each run. Connector structural Dice fell despite 19 more hits per run. Even the bounded version often highlights much more than the defect. A hit requires just one correctly highlighted pixel. Better prediction on healthy data does not guarantee better outlines.

Including the three unchanged categories from the [previous experiment](SHARED_PATCH_SURVIVAL.md) gives the following totals. They are assembled from separate evaluations on the same splits. The main inspector is unchanged.

| Standalone experiment | Logical hits of 561 | Physical hits of 432 | Healthy alarms of 575 |
|---|---:|---:|---:|
| Before | 265 / 266 | 171 / 178 | 38 / 30 |
| With region expectations | 348 / 349 | 195 / 202 | 40 / 34 |

A separate OpenCV recount found 2,046,033 / 2,043,055 false positive pixels in the bounded connector structural evaluation, up from 245,708 / 253,229. On the 31 photos where the region check fired in that evaluation, just 141,026 of 1,957,752 highlighted pixels overlapped the defect in either run. For example, on damaged connector 055 the warning covered all 17,990 defective pixels and another 117,934 healthy pixels.

The detector still needs local evidence of which part of a connection is wrong. The count search, color measurement, region assignment, alarm limits and outline rules are engineered. Test feedback informed development. Independent evaluation on unseen products remains open.

## Reproduction

The [complete report](shared_patch_balance_results.txt) includes the network and three controls, the validation choice and the two outline rules. The suffix `_first` means the surface detector fills empty predictions. The selected and bounded rows also include this fallback.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MALLOC_ARENA_MAX=1 MALLOC_TRIM_THRESHOLD_=33554432 MALLOC_MMAP_THRESHOLD_=8388608
.artifacts/vision/bin/python -B -m normal_parts.shared_patch_balance \
  ~/Downloads/juice_bottle .artifacts/cross/{breakfast_box,screw_bag} \
  .artifacts/five/{pushpins,splicing_connectors} | diff -u shared_patch_balance_results.txt -
.artifacts/vision/bin/python -B -m unittest tests.test_shared_patch_balance tests.test_shared_patch_joint
```

All 155 lines matched a replay with separately generated surface predictions. The 127 lines shared with the initial experiment also matched before and after adding predictor selection and bounded outlines. The independent connector recount used the same fitted prediction procedure, reconstructed the bounded masks separately and verified all six pooled scores and hit counts. These checks cover repeatability on the benchmark.

# Did the part change type, or did something break?

In screw bag 016 a broken washer confused the [inventory model](SHARED_DENSE_MOBILE.md). The earlier joint check looked at the part whose identity was least certain. That happened to be an intact washer. The actual broken part received a confident classification.

We trained a [damage classifier](normal_parts/shared_dense_corruption.py) to look at the condition of each object independently of its predicted type. In both runs its selected patch on 016 contained **516 of 531 damaged pixels**. The rectangle still covered 2,597 pixels. Selecting the right item is only the first step toward drawing an accurate outline.

## How to teach the network about damage

1. Keep the existing [recount and color corrections](SHARED_DENSE_REPAIR.md). The count, crop width and candidate centers come from the earlier occurrence detector. Only screw bags have a stable mobile inventory in these five collections.
2. Take a 24 × 24 crop from one of the expected objects in the first 96 healthy training photos. Cut a small disk out of it and fill the hole with pixels from a lower-ranked candidate in a healthy photo. The network sees intact and edited versions of the same item. No real damage labels enter training.
3. Train a convolutional classifier to tell the two versions apart. Rotate the examples by quarter turns and average scores over four orientations at inspection time. Compare one classifier with the average of three initialized at the run seed and the next two integers.
4. For a bag with no inventory warning, highlight the most suspicious crop only when it scores above every healthy training and validation crop. Skip photos with a prior correction, a shortage or an extra part.
5. For a suspected substitution, compare that same threshold with a second rule. The guarded version requires some identity confidence below the training minimum and a damage score above the training maximum. The highest damage score selects the patch, even if a different item triggered identity uncertainty. The eligibility rules are manually chosen.

## What changed

Both runs used the same 341 bags. Values below follow seeds 42 and 7. A hit requires at least one correctly highlighted pixel. The [full report](shared_dense_corruption.txt) gives the exact test indices and all three Dice scores.

| Review | Physical hits / 82 | Healthy alarms / 122 | Mean structural Dice per photo | Pooled structural Dice | Pooled combined Dice |
|---|---:|---:|---:|---:|---:|
| Recount with color | 26 / 24 | 0 / 2 | 20.670 / 19.127% | 16.141 / 18.152% | 77.735 / 77.928% |
| One classifier | 39 / 31 | 1 / 2 | 25.680 / 22.016% | 36.357 / 19.041% | 79.303 / 77.864% |
| One classifier with guard | 39 / 31 | 1 / 2 | 25.680 / 22.016% | 36.357 / 19.041% | 79.303 / 77.864% |
| Three classifiers | 35 / 32 | 0 / 2 | 24.620 / 22.316% | 23.804 / 19.092% | 78.538 / 77.853% |
| Three classifiers with guard | 35 / 32 | 0 / 2 | 25.020 / 22.716% | 37.710 / 27.093% | 79.390 / 78.690% |

We continued with the guarded average. It increased physical hits in both runs without adding healthy alarms. The single network found four more damaged photos in the first run, while adding one healthy alarm. The guard changed the averaged prediction on just one photo per run, bag 016. Removing that broad warning explains the large pooled change. All variants retained 51 / 50 logical hits out of 137. Pooled logical Dice was 80.192 / 80.043% for the average and 80.158 / 80.043% for the single network.

The general thresholds for the average were 5.3102 / 4.9034. The guarded substitution cutoffs were 2.6732 / 4.0266. These are unbounded classifier scores. Bag 032 illustrates sensitivity to the initial detector. The selected patch covered all 654 damaged pixels in one run and zero in the other. The benchmark informed development and the main inspector remains unchanged.

## Reproduce

```bash
python -m normal_parts.shared_dense_corruption ~/Downloads/juice_bottle \
  .artifacts/cross/{breakfast_box,screw_bag} \
  .artifacts/five/{pushpins,splicing_connectors}
python -m unittest tests.test_shared_dense_corruption
```

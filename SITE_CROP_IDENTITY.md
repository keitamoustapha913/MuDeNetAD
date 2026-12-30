# Does recognizing a rotated crop help locate a defect?

[Connected patch counts](SITE_PATCH_INVENTORY.md) struggled on moving inventories. This experiment starts with [repeatable sets](SITE_SET_COMPLETION.md) and asks two separate questions. Can the network identify the same region after movement? Can any selection of these regions explain the annotated defects?

## Recognizing regions

The [encoder](normal_parts/site_crop_identity.py) receives a centered, masked color crop and its silhouette, padded to a square and resized to 24 by 24 pixels. Absolute position and scale are discarded. During each of 250 steps it receives 32 randomly sampled healthy regions and a rotated and shifted copy of each. It learns to match each original to its copy and each copy to its original using a symmetric contrastive loss. The four source collections alternate. The held-out collection supplies its own proposals but no encoder updates.

On complete healthy validation sets we rotate each crop by 1.2 radians and shift it by 0.08 normalized coordinates along each axis with opposite signs. We ask which original in that photo has the most similar representation. The control compares normalized color and silhouette values averaged over three by three blocks. Pairs show seeds 42 and 7.

| Product | Candidates per set | Complete validation photos | Direct retrieval | Neural retrieval |
|---|---:|---:|---:|---:|
| Juice bottle | 2 | 53/54 | 53.77% | 100 / 100% |
| Breakfast box | 2 | 62/62 | 50.00% | 100 / 100% |
| Screw bag | 4 | 26/60 | 40.38% | 87.50 / 94.23% |
| Splicing connectors | 2 | 53/60 | 49.06% | 75.47 / 88.68% |
| Pushpins | 15 | 69/69 | 4.93% | 20.00 / 17.20% |

These scores measure recognition of a transformed copy. They do not prove that the region is a complete object or that different instances of the same type share an identity.

## How much of the defect can the proposed regions cover?

For this diagnostic alone, we use each annotation to select the best possible union of disjoint regions. Sort by the proportion of each region inside the annotation and evaluate every prefix. At an optimum, adding any excluded region with purity above half the current Dice would improve the result, as would removing an included region below that value. This gives an exact per-photo upper bound. Incomplete sets predict nothing and count as zero. This bound applies only to the whole-region output with this count requirement.

| Product | Best possible mean logical Dice | Logical cases reachable | Best possible mean structural Dice | Structural cases reachable |
|---|---:|---:|---:|---:|
| Juice bottle | 16.12% | 100/142 | 12.19% | 77/94 |
| Breakfast box | 37.46% | 75/83 | 17.32% | 84/90 |
| Screw bag | 1.89% | 27/137 | 0.24% | 6/82 |
| Splicing connectors | 3.64% | 68/108 | 0.86% | 17/85 |
| Pushpins | 50.52% | 76/91 | 3.34% | 75/81 |
| All five | 18.98% | 346/561 | 7.10% | 259/432 |

Even perfect selection would miss most logical screw bag defects. Improving the identity classifier alone cannot repair missing support or outline small defects inside large regions.

## Actual localization

For complete sets, each region can independently match any healthy training crop. A second control restricts matches to the 16 training sets nearest to the query mean embedding. The third uses minimum-cost one-to-one assignment inside each shortlisted set and retains the lowest total cost. Each method flags regions above its largest healthy validation distance. All methods use cosine distance. The three columns report pooled combined Dice including healthy false positives.

| Representation | Independent | Shortlist | One-to-one |
|---|---:|---:|---:|
| Direct | 17.68% | 10.84% | 10.90% |
| Neural seed 42 | 6.39% | 8.73% | 8.35% |
| Neural seed 7 | 8.63% | 10.23% | 11.46% |

Direct independent matching reached 59.79% combined Dice on pushpins but 0% on screw bags. The rotation objective improved crop retrieval while losing useful anomaly evidence. We kept it experimental.

## Combining with the shared patch network

We tested whether the direct independent match adds useful outlines to the [conditional count network](SITE_PATCH_INVENTORY.md). The [comparison](normal_parts/site_crop_fusion.py) includes an unconditional union and a rule requiring the expected number of proposals in every healthy validation image. Only boxes and pushpins passed that rule. A replacement control uses the region output in place of the patch prediction when the count is stable and a region alarm exists.

| Rule | Logical Dice (%) | Structural Dice (%) | Combined Dice (%) | Mean combined Dice (%) | Defects overlapped | Healthy alarms |
|---|---:|---:|---:|---:|---:|---:|
| Patch | 38.43 / 39.41 | 14.77 / 13.56 | 34.74 / 35.20 | 16.50 / 16.02 | 309 / 291 | 26 / 24 |
| Union everywhere | 41.67 / 42.04 | 13.27 / 12.64 | 36.84 / 36.84 | 18.96 / 18.69 | 429 / 423 | 40 / 40 |
| Union when stable | 42.20 / 42.63 | 12.73 / 12.04 | 37.50 / 37.54 | 19.60 / 19.20 | 383 / 372 | 36 / 35 |
| Replace when stable | 37.01 / 37.52 | 13.21 / 12.49 | 33.27 / 33.40 | 18.47 / 18.13 | 382 / 371 | 36 / 35 |

The stable union improved pushpin combined Dice from 28.18 / 25.84% to 42.65 / 40.61%. Breakfast box combined Dice fell from 47.44 / 48.72% to 44.78 / 44.75%. Stable counts alone cannot tell whether an entire region is a useful defect outline. These retrospective results include an engineered gate and direct matching. They do not change the main hybrid detector.

We repeated all ten encoder fits on cached crops and verified identical weights and per-image localization counts. The direct controls also reproduced their counts. We replayed fusion from cached patch logits and crops and verified every output count, including agreement with the separate patch and region evaluations. The ceiling calculation passed a comparison against exhaustive subset search on small random masks.

## Reproduction

Use the [five dataset roots](SITE_SWAP_INVENTORY.md#reproduction) in the documented order.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python -m normal_parts.site_crop_identity "${roots[@]}"
python -m normal_parts.site_crop_fusion "${roots[@]}"
python -m unittest tests.test_site_crop_identity tests.test_site_set_completion tests.test_set_completion
```

# Does learning a stable total teach the network to count?

When a component moves across a bag, one side loses what the other gains. We trained a small network to discover quantities with this behavior using healthy photographs alone. The [earlier pattern study](SITE_PATTERN_MASS.md) counted clustered textures. The [new network](normal_parts/site_complement.py) learns spatial features directly from color images, with no supplied product name, coordinates, count or anomaly examples. Every collection fits its own weights with the same algorithm.

## Training and controls

The network turns a 128 by 128 normalized image into four 32 by 32 response maps. At each training step, divide each map into a 4 by 4, 8 by 8 or 16 by 16 grid. Assign each tile randomly to one of two groups, using the same partition for all 16 photos in a batch. For each channel, sum the responses on either side. Encourage the two sums to have a correlation of minus one across photos and penalize correlations across channels. The same partition within a batch prevents a changing number of tiles from explaining the correlation.

We compare 250 steps of this objective with untrained weights and a control that pairs the second sum with the next photo in the batch. A visibility variant also requires nonnegative responses, discourages a response to a temporal median image formed from every fourth healthy training photo, and penalizes relative changes in the total. These three modifications are tested together.

## What counts as a warning?

The global detector standardizes each channel total using healthy training statistics. It compares the norm of the four deviations with the largest healthy validation norm. An alarm highlights locations with above-average variability across healthy training photos. This broad mask is shared by every global alarm in that collection.

The local detector averages the maps over windows of width 2, 4, 8 and 16 cells. It compares each location with its training distribution and divides each scale's deviation norm by its healthy validation maximum. A peak above one starts a warning. We grow the outline through connected cells above half the scale-normalized limit. These choices are engineered. Both methods include healthy false positives in pooled Dice and misses in the per-photo mean.

## Local warnings across five products

Pairs show seeds 42 and 7. These are standalone grown local masks on 1,568 photographs.

| Training | Logical Dice (%) | Structural Dice (%) | Combined Dice (%) | Mean combined Dice (%) | Defects overlapped out of 993 | Healthy alarms out of 575 |
|---|---:|---:|---:|---:|---:|---:|
| Untrained | 24.20 / 24.67 | 7.34 / 4.91 | 21.29 / 21.52 | 5.49 / 4.85 | 177 / 146 | 27 / 36 |
| Shuffled pairs | 17.98 / 22.85 | 7.28 / 11.10 | 16.27 / 21.93 | 4.24 / 5.91 | 153 / 169 | 41 / 44 |
| Complementary pairs | 27.96 / 26.96 | 10.57 / 9.19 | 26.14 / 25.07 | 6.10 / 6.11 | 172 / 175 | 29 / 38 |
| Also require visibility | 27.33 / 26.98 | 15.67 / 18.40 | 26.39 / 26.30 | 6.53 / 8.24 | 174 / 223 | 33 / 36 |

On pushpins, logical Dice rose from 6.81 / 4.75% with random filters to 43.45 / 43.65% with complementary training. On screw bags it reached only 0.09 / 0.10%. A strong response on one product does not establish a general counting mechanism.

## Combining with the patch inventory classifier

The [patch classifier](SITE_PATCH_INVENTORY.md) learns from synthetic edits on four products. Its target product supplies healthy references. The extra local detectors above train on that target's healthy images. Agreement means the two grown masks overlap somewhere in a photo. When they agree, we can add both outlines or use them only when the patch classifier is silent.

| Rule | Logical Dice (%) | Structural Dice (%) | Combined Dice (%) | Mean combined Dice (%) | Hits | Healthy alarms |
|---|---:|---:|---:|---:|---:|---:|
| Patch classifier | 38.43 / 39.41 | 14.77 / 13.56 | 34.74 / 35.20 | 16.50 / 16.02 | 309 / 291 | 26 / 24 |
| Always add complementary | 36.75 / 37.30 | 15.19 / 13.65 | 33.41 / 33.49 | 15.40 / 15.58 | 354 / 350 | 51 / 56 |
| Always add visibility | 37.18 / 37.83 | 18.38 / 17.97 | 34.49 / 34.66 | 16.64 / 16.69 | 364 / 380 | 51 / 55 |
| Add both on agreement | 36.49 / 37.01 | 18.61 / 17.50 | 33.87 / 33.87 | 15.42 / 15.39 | 337 / 342 | 42 / 40 |
| Add only overlapping pixels | 37.27 / 38.37 | 17.33 / 14.88 | 34.30 / 34.61 | 15.97 / 15.94 | 334 / 336 | 42 / 40 |
| Agreement on blank photos only | 37.95 / 38.64 | 20.37 / 19.40 | 35.32 / 35.57 | 17.21 / 17.25 | 334 / 336 | 42 / 40 |

The last rule recovered 25 / 45 defects at the cost of 16 extra healthy alarms per run. It improved pooled structural and combined Dice while reducing pooled logical Dice. The main hybrid detector remains unchanged.

## Can the network balance an inconsistent image?

We divide healthy validation photos into an eight by eight grid and permute the photos independently at each tile position. This preserves the distribution of each tile while disrupting relationships between tiles. For each response channel we divide the variance of the total by the sum of variances across the 64 tiles, then average the four ratios. Independent tile responses would give a population ratio of one. A small value indicates that fluctuations cancel. The mixed inputs have artificial seams, so this diagnostic is not a physical defect benchmark.

An overlapping filter can produce large positive and negative changes on opposite sides of the same edge. Such responses can cancel even on an inconsistent image. A second architecture limits each response to a disjoint four by four input patch using two stride-two convolutions with two by two kernels and a final pointwise convolution. Its receptive field and parameter count also change.

| Product | Overlapping, healthy | Overlapping, mixed | Disjoint, healthy | Disjoint, mixed |
|---|---:|---:|---:|---:|
| Juice bottle | 0.0146 / 0.0138 | 0.0841 / 0.0912 | 0.1808 / 0.1267 | 0.8292 / 0.9611 |
| Breakfast box | 0.0095 / 0.0085 | 0.0153 / 0.0117 | 0.4795 / 0.2483 | 0.8581 / 1.3004 |
| Screw bag | 0.0110 / 0.0046 | 0.0218 / 0.0109 | 0.3224 / 0.6250 | 0.9007 / 0.9975 |
| Pushpins | 0.0053 / 0.0059 | 0.2623 / 0.4831 | 0.0155 / 0.0130 | 0.7985 / 0.7827 |
| Splicing connectors | 0.0237 / 0.0201 | 0.1162 / 0.0651 | 0.1755 / 0.2312 | 0.9920 / 1.1957 |

The overlapping detector still shows strong cancellation on mixed bags. Removing overlap brings the mixed ratio close to one while the healthy ratio also rises. The result is consistent with a local cancellation shortcut. It does not show that the remaining variation represents physical quantities.

For whole-image logical classification, bag AUROC was 54.4 / 59.5% before the change and 55.3 / 59.1% afterward. An untrained network scored 59.1 / 64.6%. On pushpins the corresponding figures were 86.9 / 86.8%, 85.3 / 85.7% and 49.7 / 58.4%. This suggests that some of the predictive signal depends on the product.

Using the disjoint features for grown local warnings raised mean logical Dice across all five from 9.68 / 9.65% to 13.27 / 15.59%. Pooled logical Dice reached 28.33 / 31.32%, and combined Dice reached 26.30 / 29.38%. Healthy alarms rose from 29 / 38 to 53 / 63. Logical screw-bag localization remained at 0.00 / 0.07%. Whole-image balance alone is a poor training target for learning individual part identities.

## Verification and reproduction

Refitting the overlapping and disjoint detectors on cached 128 by 128 images reproduced every response for both seeds and all five products. A separate replay of the untrained, shuffled, complementary and visibility responses reproduced the per-image pixel counts for the five outline rules and six patch combinations. These comparisons use a familiar development benchmark. The blended model uses target-specific healthy training examples.

Use the [five dataset roots](SITE_SWAP_INVENTORY.md#reproduction) in the documented order. The optional blend fits the patch classifier as well. The command prints each channel's validation ratio followed by its mixed ratio, then logical AUROC and alarms, structural AUROC and alarms, and healthy alarms. The two AUROCs and alarm counts use the global score, independently of the local masks.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python -m normal_parts.site_complement "${roots[@]}" --blend
python -m unittest tests.test_site_complement tests.test_site_grid_resolution tests.test_site_transfer_residual
```

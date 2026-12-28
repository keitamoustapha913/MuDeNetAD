# Which visual changes belong together?

A normal icon and normal liquid can form an abnormal pair. We want to learn which changes typically occur together without defining the two regions in advance. The [earlier attention test](SITE_ATTENTION.md) improved prediction on healthy photos but struggled to localize logical defects. Here we reconstruct a whole grid at once and check how much the result depends on relationships.

## Learning on healthy photos

Each photograph provides the [same 16 by 16 grid](SITE_AGREEMENT.md) of six color and texture measurements per cell. For each collection we center and standardize each measurement using healthy training photos, with a floor of three intensity units on the scale. Principal component analysis identifies directions of joint variation across the grid. A direction can include cells far apart in the image. These directions do not necessarily correspond to physical parts.

A small neural network with one 16-unit hidden layer predicts a gain between zero and one for each direction. A high gain preserves that pattern during reconstruction. The inputs are logs of three measurements.

- Variation along the direction in healthy training photographs.
- Expected variation if each cell came from an independently drawn healthy photograph, keeping its six measurements together.
- The largest fraction of the direction's squared weight in any one cell.

For each rotation, four products train the network. The fifth supplies its own healthy training statistics and healthy validation alarm threshold. Its validation images never update the network. No product names or supplied geometry enter the network.

Let V be the average squared projection of healthy validation photos on a direction and N the independent-cell variation from training. For gain g we minimize the mean of `(1-g)^2 V + 0.25 g^2 N`. This is the expected squared error after adding independent zero-mean cell noise at half amplitude. We compute the expectation from the covariance of each cell, without rendering noisy photos. The statistical control uses the closed-form gain `S/(S+0.25 N)` where S is the training variance.

We score each cell by the length of its six reconstruction residuals. A damaged region can influence its own reconstruction. Two additional passes restrict the residual carried into the next input to twice the current image median length. We always measure the final error against the original input. We explored several noise strengths, regularization settings and pass counts on this development benchmark. The comparisons are retrospective.

## Do relationships matter?

We independently permuted the training photographs at every position before learning the held-out product's directions. Each position still has exactly the same examples. This breaks correspondence between positions while preserving local appearance. The same transferred network scores both versions.

The table reports mean recall within the 26 highest-scoring cells out of 256. Ties share the remaining area. Each defective photo counts equally. This diagnostic gives every method about 10% of the image to mark. A constant score achieves 10.16%.

| Held-out product | Photos | Local deviation | Statistical, refined | Shuffled network, 42 / 7 | Network, refined, 42 / 7 |
|---|---:|---:|---:|---:|---:|
| Bottle | 142 | 50.79% | 65.25% | 51.98 / 51.93% | 64.70 / 64.76% |
| Box | 83 | 32.67% | 31.61% | 31.25 / 31.29% | 31.74 / 31.80% |
| Bag | 137 | 16.79% | 18.39% | 16.84 / 16.71% | 18.71 / 18.77% |
| Pins | 91 | 30.12% | 41.45% | 27.41 / 27.52% | 40.96 / 40.60% |
| Connector | 108 | 27.94% | 37.40% | 28.22 / 28.27% | 39.95 / 39.00% |
| All photos | 561 | 32.06% | 39.60% | 31.77 / 31.76% | 39.98 / 39.77% |

Before refinement the network reached 39.50 / 39.48% and the statistical control reached 39.29%. The [distant reference comparison](SITE_RERANK.md) previously reached 37.29% under this area budget.

We resampled paired per-photo differences 2,000 times with seed 59. The 95% percentile intervals below describe variation among these photos. They do not measure uncertainty about unseen products.

| Difference in recall points | Seed 42 | Seed 7 |
|---|---:|---:|
| Network minus shuffle | +8.20 [6.86, 9.60] | +8.01 [6.57, 9.44] |
| Network minus statistical | +0.37 [−0.24, 1.06] | +0.17 [−0.39, 0.71] |

The relationships help, especially on bottles, pins and connectors. The evidence for a benefit from the neural gain over the statistical gain is inconclusive.

## Can this replace the detector?

For a standalone mask we set a limit at the 95th percentile of the maximum score on healthy validation images. Each cell exceeding the limit fills its corresponding area by nearest-neighbor resizing. Pooled logical Dice includes predictions on the healthy test set.

| Product | Healthy alarms, both seeds | Logical Dice, 42 / 7 |
|---|---:|---:|
| Bottle | 2/94 | 14.86 / 15.10% |
| Box | 0/102 | 38.23 / 38.25% |
| Bag | 8/122 | 0.18 / 0.18% |
| Pins | 10/138 | 0.33 / 0.33% |
| Connector | 8/119 | 5.81 / 5.78% |

Ranking regions and producing a usable mask are different problems. All five standalone Dice scores fall below the logical goal. The grid has no explicit inventory, moving-part assignment or learned boundary decoder. We kept this experiment separate from the benchmark detector.

## Reproduction

The fresh run from images matched a separate replay on cached grids for both seeds at the displayed precision. Both used all 561 logical and 575 healthy test images. The tests also check the expected independent variation by enumerating every combination on a small example and verify that an incompatible pair can score highly even when both individual values are familiar.

```bash
python -m normal_parts.site_spectral_context_check "$JUICE" "$BREAKFAST" "$BAGS" "$PINS" "$CONNECTORS"
python -m unittest tests.test_site_spectral_context tests.test_site_agreement tests.test_site_attention
```

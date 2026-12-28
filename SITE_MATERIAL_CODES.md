# Discovering materials that recur in the same places

The [inventory model](SITE_MOBILE_MATERIAL.md) accepts repeated positions or distinct mobile objects. Healthy breakfast boxes have neither a fixed number of visible food pieces nor fixed positions for the pieces. What recurs is the *kind* of material in each area.

## Learning without compartment coordinates

For every sixth healthy training image, sample a grid at eight-pixel intervals. Describe a patch by its average color and three measures of local texture, each averaged over two window sizes. A small neural network with 48 and 32 hidden units maps these 12 values to probabilities for eight unnamed classes. It sees neither coordinates nor product names. Eight is a capacity limit.

During training, sample the same location in two randomly drawn healthy photos. Maximize mutual information between the two predicted distributions over a batch. This rewards repeatable classes while discouraging a single class everywhere. The control samples the locations independently.

For each grid location, average the training predictions and take the most likely class. Agreement measures how often the validation photo predicts that same class there. Seeds are 42 / 7 throughout.

| Collection | Agreement on healthy validation images |
|---|---:|
| Breakfast box | 94.00 / 92.43% |
| Juice bottle | 81.61 / 85.57% |
| Splicing connectors | 63.48 / 65.85% |
| Screw bag | 85.81 / 86.65% |
| Pushpins | 80.85 / 75.28% |

With shuffled locations, agreement on boxes fell to 76.51 / 80.06%. This control measures spatial consistency. Agreement alone can be misleading if the network assigns the same class everywhere.

We keep connected regions that occupy at least 5% of the grid and have an interior radius at least 6% of the shorter grid dimension. The shared model also requires each retained region to fill over 40% of its bounding rectangle, dropping a thin surrounding frame. It requires two distinct retained classes and at least 90% agreement. Both box fits supplied three regions. The selection criteria were chosen after inspecting this benchmark.

## What was being missed?

The initial check measured how much probability each compartment lost for its expected class. We set the upper limit to the maximum on validation photos. A compartment can still look mostly like its usual material when its mixture changes. The first detector completely missed 33 / 32 of 83 logical photos.

We kept the learned regions and measured the mean and standard deviation of each of the first 48 hidden activations within a region. All 351 healthy training images supply a mean and covariance for each 96-dimensional vector. Add a ridge of 10% of the average diagonal variance, floored at 1e-8, before inverting the covariance. Flag scores above the maximum squared Mahalanobis distance seen in the 62 healthy validation photos for that region.

The whole-region variant highlights the entire flagged region. The adaptive variant narrows the mask to cells assigning less than half their probability to the usual material when average class disagreement exceeds 1.5 times its validation maximum. This rule addresses foreign materials that occupy only part of a region.

## Logical localization on breakfast boxes

| Method | Healthy alarms / 102 | Logical hits / 83 | Mean logical Dice | Pooled logical Dice |
|---|---:|---:|---:|---:|
| Initial class check, whole region | 16 / 20 | 50 / 51 | 42.91 / 44.17% | 56.29 / 56.97% |
| Initial class check, mismatching cells | 16 / 20 | 50 / 51 | 40.91 / 40.69% | 60.30 / 59.58% |
| Class check on the same interiors, whole region | 16 / 20 | 50 / 51 | 43.61 / 44.17% | 58.07 / 56.97% |
| Hidden features, whole region | 0 / 0 | 72 / 71 | 65.67 / 61.69% | 72.87 / 70.29% |
| Hidden features, adaptive outline | 0 / 0 | 72 / 71 | 68.09 / 61.25% | 75.42 / 70.18% |

The initial check used all regions before the rectangle coverage filter. A fresh fit of the class check on the same interiors left the hit and healthy alarm counts unchanged. Comparing the whole-region rows on identical interiors isolates the feature change. The two hidden-feature variants use identical regions. The adaptive outline improved seed 42 and slightly lowered seed 7. Both variants raised alarms on 34 of 90 structurally damaged boxes in each run. Those alarms have not been evaluated as structural localization.

The shared model tries fixed locations and mobile parts first. The new fallback extends coverage to boxes, with a remaining gap to the 80% logical target. It does not replace the [hybrid benchmark](FIVE_PRODUCT_PROGRESS.md). Training uses healthy examples. Test images and annotations informed retrospective design choices.

## Reproduction

```bash
python -m normal_parts.site_material_codes_check "$JUICE" "$BREAKFAST" "$BAGS" "$PINS" "$CONNECTORS"
python -m normal_parts.site_material_codes_check "$BREAKFAST" --shuffle
python -m normal_parts.site_material_codes_check "$BREAKFAST" --interiors
python -m normal_parts.site_mobile_material_check "$BREAKFAST" "$JUICE" "$CONNECTORS" --shared
python -m unittest tests.test_site_material_codes tests.test_site_mobile_material
```

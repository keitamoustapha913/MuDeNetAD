# Does an unfamiliar color reveal damage outside a tracked part?

The [inventory predictor](SITE_INVENTORY_CHECK.md) is strongest at logical defects. Some damaged sites contain colors that are rare throughout a collection, including regions without a reliable component model. We tested the same check on all five collections. Each collection supplies only healthy training and validation images during fitting.

## Counting and predicting color frequency

Quantize each channel to 32 levels. The direct control counts all 32,768 possible colors in the training photos. It marks a pixel as unusual when its bin is empty. The learned alternative uses two hidden layers of 48 units to regress the logarithm of one plus the count from the three quantized channel values. Each training batch samples half its colors uniformly from the cube and half from occupied bins. The experiment compares predicted log counts below 1, 2, 3 and 4.

For each method count unusual pixels in every 9 by 9 window. Calibrate the largest count on healthy validation images. Flag a window if it exceeds the calibration maximum and grow each warning into connected windows with at least two unusual pixels and at least 30% of that maximum. This is a color-only comparison. An overlap need only cover one correct pixel.

## Combining the direct check with inventory

The optional `--unseen` check leaves every nonempty warning intact. An empty prediction can change only if the peak is more than twice the validation maximum. Once accepted it uses the ordinary outline. The stricter margin was chosen after healthy alarms appeared in the direct control. This check can recover missed damage but cannot fix an incorrect inventory alarm on a damaged photo.

## Reproduction

```bash
python -m normal_parts.site_color_density_check "$JUICE" "$BREAKFAST" "$BAGS" "$PINS" "$CONNECTORS"
python -m normal_parts.site_inventory_check "$PINS" "$CONNECTORS" "$BREAKFAST" "$BAGS" "$JUICE" --partial --local --unseen
python -m unittest tests.test_site_color_density tests.test_site_motion_inventory
```

The first command reports the collection, seed, method, validation limit, healthy alarms, logical alarms, structural overlaps, pooled structural Dice and mean Dice per damaged photo. The second runs the complete shared predictor including the [local patch](SITE_REGION_EXCHANGE.md) and [partial component](SITE_PARTIAL_COMPONENT.md) experiments. The benchmark informed development.

## First color-only run

| Seed 42 method | Healthy alarms / 575 | Structural overlap / 432 | Pooled structural Dice | Mean per damaged photo |
|---|---:|---:|---:|---:|
| Unseen colors | 3 | 84 | 4.084% | 9.635% |
| Predicted log count below 1 | 7 | 65 | 2.581% | 6.754% |
| Below 2 | 5 | 65 | 2.948% | 7.797% |
| Below 3 | 18 | 70 | 4.719% | 8.585% |
| Below 4 | 21 | 54 | 2.944% | 6.937% |

The direct count covered more photos and raised fewer healthy alarms than any learned threshold in this run. The threshold of three gave higher pooled Dice but raised six times as many healthy alarms. None of the methods is an adequate standalone structural detector. The direct result is identical by construction across seeds.

## Second start and first integrated checks

| Seed 7 method | Healthy alarms / 575 | Structural overlap / 432 | Pooled structural Dice | Mean per damaged photo |
|---|---:|---:|---:|---:|
| Unseen colors | 3 | 84 | 4.084% | 9.635% |
| Predicted log count below 1 | 3 | 50 | 2.140% | 5.945% |
| Below 2 | 3 | 60 | 3.077% | 7.598% |
| Below 3 | 2 | 49 | 2.587% | 7.018% |
| Below 4 | 22 | 49 | 2.636% | 6.513% |

The learned estimates varied across seeds. At seed 7 the threshold of three saved one healthy alarm relative to direct counting but covered 35 fewer damaged photos. There is no consistent neural advantage here.

The first shared predictor run with the strict empty-mask check recovered 24 damaged pushpin photos and eight damaged connector photos. Structural Dice rose from 15.60% to 30.55% on pins and from 13.95% to 14.77% on connectors. It also recovered two logical connector photos. Neither collection raised a healthy alarm. These seed 42 results use the same test photos for both comparisons.

## Full first pass with the three additions

This seed 42 pass evaluated the same 1,568 photographs as the [shared baseline](SITE_INVENTORY_CHECK.md). It included the local region, partial component and unseen color options. It preceded the [axis damage experiment](SITE_AXIS_DAMAGE.md).

| Product | Logical Dice | Structural Dice | Combined Dice | Structural misses |
|---|---:|---:|---:|---:|
| Juice bottles | 85.285% | 74.405% | 83.917% | 10/94 |
| Breakfast boxes | 86.994% | 75.441% | 84.087% | 52/90 |
| Screw bags | 88.882% | 3.124% | 80.927% | 47/82 |
| Pushpins | 91.398% | 30.550% | 89.766% | 43/81 |
| Splicing connectors | 94.022% | 14.767% | 89.918% | 68/85 |
| Pooled | 89.288% | 53.061% | 84.740% | 220/432 |

The three additions together reduced structural misses by 50 and logical misses by two. Healthy alarms stayed at 16/575. Relative to the local and partial checks on their own, the color check recovered one damaged box and six damaged bags. The pooled structural score remains below 85% on every collection. Mean per-photo Dice was 79.481% logical, 28.512% structural and 57.307% combined.

## Second complete five-product pass

The same command with seed 7 finished all 1,568 photographs. These runs precede the separate [fragment](SITE_AXIS_DAMAGE.md) and [opening](SITE_COMPACT_CORE.md) experiments.

| Product | Logical Dice | Structural Dice | Combined Dice | Structural misses |
|---|---:|---:|---:|---:|
| Juice bottles | 86.894% | 85.089% | 86.679% | 0/94 |
| Breakfast boxes | 83.958% | 68.964% | 80.240% | 54/90 |
| Screw bags | 90.220% | 3.571% | 82.527% | 46/82 |
| Pushpins | 91.629% | 30.889% | 90.003% | 43/81 |
| Splicing connectors | 93.994% | 15.699% | 89.898% | 68/85 |
| Pooled | 89.370% | 50.772% | 84.656% | 211/432 |

Seed 7 missed 21 of 561 logical cases and raised 12 alarms on 575 healthy products. Mean per-photo Dice was 79.935% logical, 30.157% structural and 58.279% combined. Seed 42 missed 24 logical cases with 16 healthy alarms. Both starts pass all five pooled logical and all five pooled combined targets. The structural target passed only for bottles in seed 7. The 10.684 percentage point swing in bottle structural Dice and the change from ten misses to zero warrant checking sensitivity to training initialization. The benchmark photographs were the same in both runs.

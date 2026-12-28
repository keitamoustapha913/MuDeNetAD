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

# Does learning the neighborhood remove the need for tracking?

The [raw brightness experiment](SITE_COLOR_DEPTH.md) missed every fully desaturated test disk on screw bags when given arbitrary crops. We investigated whether predicting a mask from neighboring pixels could improve on a fixed comparison with the local average. We use exactly one set of neural weights per seed for all five products. No product ID, coordinates, label tracker, inventory or wire model enters the network.

## Training and evaluation

For each of 1,083 healthy training images from boxes, bags and pins, we take the most colorful of eight sampled patches using the same rule as the earlier crop experiment. We sample smaller windows and insert rotated rectangular marks. Each mark moves channels toward the local maximum or mean with a random strength, with a quarter of the draws using full strength. Only changed pixels receive positive supervision.

The inputs are maximum intensity, channel spread and logarithmic channel spread. Four spatial convolution layers with 16 channels and dilations 1, 1, 2 and 3 give a 15 by 15 receptive field. A final pointwise layer produces one logit per pixel. Training uses 600 updates with 12 windows per update and a positive weight of five in the binary cross-entropy loss. The two remaining products supply no gradient updates. Each collection supplies healthy validation images for its own alarm threshold.

The [crop protocol](SITE_COLOR_DEPTH.md#removing-the-trackers) uses one held-out disk per good test image. Each run uses the same 575 photographs across settings. The threshold is the 95th percentile of healthy validation crop maxima. Dice is averaged by edited crop, including misses. All paired results show seeds 42 / 7.

| Product | Median absolute channel change at full strength | Healthy alarms | Half-strength mean Dice | Full-strength mean Dice |
|---|---:|---:|---:|---:|
| Bottle | 45.74 | 3 / 1 | 7.97 / 22.70% | 79.35 / 86.12% |
| Box | 53.04 | 6 / 3 | 60.34 / 39.35% | 96.79 / 94.77% |
| Bag | 4.85 | 7 / 1 | 0 / 0% | 87.29 / 82.62% |
| Pins | 16.28 | 4 / 11 | 27.76 / 25.49% | 93.97 / 93.65% |
| Connector | 46.66 | 1 / 1 | 6.77 / 0% | 68.91 / 39.34% |

The change measurement is the median across photos of the mean absolute difference on altered pixels and channels in 8-bit units. The small change in bags helps explain why halfway edits are difficult. Connectors also have low sensitivity despite a much larger change. This comparison changes the supervision, sampling and architecture together.

## A shortcut in artificial damage

At full strength the three color channels of every edited pixel become equal. We kept each disk and mask fixed and raised its blue channel by one or four levels with clipping. The network and threshold stayed fixed.

| Collection | Original mean Dice | Blue +1 | Blue +4 |
|---|---:|---:|---:|
| Bottle | 79.35 / 86.12% | 61.61 / 75.16% | 41.19 / 61.70% |
| Box | 96.79 / 94.77% | 94.56 / 92.01% | 92.02 / 86.68% |
| Bag | 87.29 / 82.62% | 49.80 / 40.32% | 0.25 / 0.22% |
| Pins | 93.97 / 93.65% | 72.82 / 72.31% | 43.18 / 41.74% |
| Connector | 68.91 / 39.34% | 44.19 / 19.09% | 32.78 / 10.08% |

Bag hits dropped from 122 / 118 to 1 / 2 at +4. The response is sensitive to near-zero spread. Four levels are also large relative to the typical bag edit. We cannot conclude that equality alone explains the results.

## Random channel offsets during training

We added a constant offset per channel drawn uniformly from integers between −5 and +5 to the entire altered training window. Offsets use a separate random stream. The clean and edited regions therefore share the same shift. Supervision still marks the original artificial changes. We recalibrated each network on the unmodified validation crops.

| Collection | Healthy alarms | Full edit mean Dice | Blue +4 mean Dice |
|---|---:|---:|---:|
| Bottle | 5 / 3 | 81.61 / 0.25% | 71.09 / 0.79% |
| Box | 12 / 5 | 97.12 / 0% | 94.32 / 0.04% |
| Bag | 17 / 17 | 51.81 / 13.01% | 7.85 / 7.45% |
| Pins | 13 / 7 | 51.35 / 0.35% | 41.43 / 0.39% |
| Connector | 3 / 6 | 38.17 / 0.07% | 30.21 / 0.03% |

The second seed almost completely lost detection on four collections. We rejected offsets alone as a robust solution.

## Adding batch normalization

We placed batch normalization between each spatial convolution and activation, keeping the channel offsets and other settings fixed. Batch statistics are frozen for evaluation.

| Collection | Healthy alarms | Half-strength mean Dice | Full-strength mean Dice | Blue +4 mean Dice |
|---|---:|---:|---:|---:|
| Bottle | 2 / 3 | 34.08 / 31.60% | 83.97 / 56.08% | 81.27 / 72.39% |
| Box | 3 / 4 | 67.94 / 48.61% | 95.77 / 73.88% | 98.28 / 91.60% |
| Bag | 4 / 11 | 0 / 0.64% | 39.30 / 10.25% | 2.13 / 7.77% |
| Pins | 5 / 9 | 28.86 / 23.65% | 57.63 / 36.47% | 44.82 / 40.45% |
| Connector | 5 / 5 | 18.07 / 0.74% | 27.32 / 4.55% | 37.41 / 26.47% |

Normalization improved the second seed on bottles, boxes and pins compared with channel offsets alone. On the +4 challenge the combined change beat the original model for both seeds on bottles, bags and connectors. Weak bag sensitivity and variation across seeds remain substantial. These measurements do not show a reliable benefit on real defects.

## Applying the original convolutional model to real photographs

We applied the original network without offsets or normalization to every remaining empty prediction after [grain](SITE_GRAIN.md). We set the limit to the maximum logit on full healthy validation images per collection, excluding the seven-pixel margin. This stricter calibration accounts for the much larger area inspected on full images. The probe received no location from the trackers.

| Seed | Eligible images | Additional healthy alarms | Defective images flagged | Correctly overlapping defects |
|---|---:|---:|---:|---:|
| 42 | 590 | 6 | 2 | 0 |
| 7 | 596 | 0 | 0 | 0 |

All eight alarms in seed 42 were breakfast boxes. Damaged photos 015 and 028 received four and one predicted pixels respectively, all outside their annotations. The prior counts kept all 15 pooled goals above threshold even with these errors. The model failed to recover any real miss under this protocol, including the four recovered by the tracked color stages. It remains a standalone diagnostic. Only the original model underwent this full-image test.

## Reproduction

The first command evaluates the fixed network on all five crop sets. The optional whole-image check prints nonempty predictions with truth, intersection and predicted area. To reproduce the incremental analysis, keep only keys with an empty incoming [grain](SITE_GRAIN.md) mask for the same seed.

```bash
python -m normal_parts.site_color_field_check "$JUICE" "$BREAKFAST" "$BAGS" "$PINS" "$CONNECTORS" --sources "$BREAKFAST" "$BAGS" "$PINS" --whole
python -m normal_parts.site_color_field_check "$JUICE" "$BREAKFAST" "$BAGS" "$PINS" "$CONNECTORS" --sources "$BREAKFAST" "$BAGS" "$PINS" --jitter
python -m normal_parts.site_color_field_check "$JUICE" "$BREAKFAST" "$BAGS" "$PINS" "$CONNECTORS" --sources "$BREAKFAST" "$BAGS" "$PINS" --jitter --normalize
python -m unittest tests.test_site_color_field tests.test_site_color_crops
```

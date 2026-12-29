# Where could a missing object have been?

The [joint assignment experiment](SITE_JOINT_RESIDUE.md) barely passed the combined target on screw bags in seed 42. Removing one photo at a time lowered combined Dice below 80% in 46 of 341 checks. Most missing-part warnings used the same 121,891 pixels, even as the bag moved. The second run used a different fixed area of 139,032 pixels.

For a missing object that can move freely, there is no unique visible hole. This benchmark often marks the available space in the bag. We can estimate that space without knowing the missing object's original position.

## Learn the available area

1. Reuse the [enclosure estimator](SITE_ENCLOSURE.md) to fit a rotated frame from background contrast. Require consistent dimensions on healthy photos. Project the centers of the detected compact components into normalized frame coordinates. Use the 0.1 and 99.9 percentiles to reduce sensitivity to isolated erroneous detections. If the unused margin exceeds three template radii, retain one radius around the observed range. In this experiment the excluded strip was about 100 and 97 pixels wide.
2. Fit the frame to each photo and remove the compact component locations and the oriented outlines of detected elongated components. A test of removing every pixel with neural foreground probability above 0.5 excluded substantial empty space. We instead use the neural network to estimate how much the outlines should expand.
3. On healthy validation photos, consider pixels within one learned compact radius outside the outlines. For network probabilities above 0.95, measure the median distance from the outline per image. The median across images was four pixels in both runs. Expand the object masks by that width and inset the outer frame by half the width.

## Check the inventory before issuing a broad warning

The network trained on healthy material in the preceding experiment provides an estimate of how much foreground remains after excluding compact parts. If this quantity falls below every validation example and the second elongated detection has a negative score, a component could be missing. This alone also incorrectly widened warnings on damaged bags. We additionally require the local contrast count to fall below the healthy validation minimum. This protected structural localization in both runs.

We identify a previous whole-region warning by matching its pixel count to the learned region area. This is a proxy for identical masks. If both elongated components have strong detections but their sorted lengths fall below their respective expected ranges, the partner network can propose just the missing segment. On logical photo 089 the first prediction shrank from 121,891 to 1,174 pixels. It retained 963 of 2,185 annotated pixels. The tighter outline still misses part of the damage.

## Screw-bag comparisons

Pairs show seeds 42 and 7. All values are Dice percentages.

| Method | Logical | Structural | Combined | Mean logical per defective photo |
|---|---:|---:|---:|---:|
| Previous | 80.440 / 85.157 | 58.853 / 54.726 | 80.042 / 84.658 | 67.193 / 70.158 |
| Fit the frame | 89.276 / 89.936 | 58.853 / 54.726 | 88.769 / 89.391 | 70.276 / 71.858 |
| Exclude detected parts | 91.059 / 91.772 | 58.853 / 54.726 | 90.506 / 91.181 | 70.933 / 72.534 |
| Neural foreground and weak detection | 92.989 / 92.720 | 38.962 / 25.855 | 91.535 / 90.328 | 72.313 / 73.225 |
| Require contrast confirmation | 92.989 / 92.720 | 58.853 / 54.726 | 92.413 / 92.119 | 72.313 / 73.225 |
| Check partner length | 93.915 / 93.647 | 58.853 / 54.726 | 93.317 / 93.025 | 72.716 / 73.672 |
| Calibrate outline width | 95.274 / 95.063 | 58.853 / 54.726 | 94.634 / 94.398 | 73.222 / 74.200 |

Much of the gain comes from aligning large missing-part masks with the enclosure. The number of completely missed logical cases remained five and four of 137. Both runs still missed 26 of 82 damaged bags. This experiment used benchmark feedback to compare widths, gates and outline policies. Frame fitting, margin rules, confirmation and the relationship between inner and outer widths are engineered. Only screw bags qualified for this check.

## Reproduction

Use the [five dataset roots](SITE_SWAP_INVENTORY.md#reproduction) in the documented order.

```bash
python -m normal_parts.site_set_route "${roots[@]}" --available-space
python -m unittest discover -s tests -p test_site_available_space.py
```

The verification reused upstream models and incoming predictions. We reloaded original photos, redetected components, refit the texture network and recalibrated the margins and widths. All seven sets of counts matched the exploratory run. All methods passed class, annotation area and overlap bounds checks across 1,568 photos per seed. The other four products were unchanged.

All 49 changed photos improved in each run. Structural counts were identical to the previous stage. Omitting any single bag left combined Dice at or above 94.564% and 94.331% respectively, compared with minima of 79.934% and 84.568% previously. This checks sensitivity of the pooled metric on a familiar benchmark. It does not test a newly trained model or an independent dataset.

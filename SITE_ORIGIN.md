# Can texture reveal material in the wrong compartment?

Breakfast box 044 contains a small patch of cereal beside the fruit. The [preceding checks](SITE_STROKE.md) gave no warning. An exploratory classifier trained on color crops assigned most of that patch to the surrounding fruit region. The combination of objects and background made the larger crop a poor guide to this small patch.

## Learning where texture belongs

We subtract a blurred grayscale photo from the original grayscale photo. This leaves fine details such as rough surfaces and edges. A small convolutional network sees 24 × 24 pixel crops sampled from the interiors of automatically discovered material regions. Its training label is the region of origin. Training samples the regions equally. No food names or defect masks are supplied.

For each region, we measure how much the strongest predicted class exceeds the score of the expected class. We smooth that difference over three by three cells. The largest response in the healthy training and validation photos sets the limit for that region. When an earlier check already raised an alarm, we keep its mask. Otherwise we retain connected areas above half the limit that contain a peak exceeding the limit. The choice of filter, window and growth rule is engineered.

## Does learning help?

We compared the classifier with a direct measurement of average absolute fine detail on the same grid. Both used the same learned regions, calibration and connected area rule. Each variant added exactly one warning in the replay of 275 photos at each seed. It was logical photo 044. No healthy alarm was added.

| Method | Predicted pixels | Overlap with 3,612 annotated pixels | Dice on 044 |
|---|---:|---:|---:|
| Previous prediction | 0 | 0 | 0% |
| Learned, seed 42 | 1,920 | 1,586 | 57.34% |
| Learned, seed 7 | 960 | 907 | 39.68% |
| Direct, both seeds | 2,752 | 2,379 | 74.76% |

The network found the misplaced material, but the simpler measurement outlined more of it. One example cannot establish a general advantage for either method. Test failures influenced the experiment. A fresh fit on the same discovered regions reproduced all 275 standalone neural masks per seed. The direct implementation also reproduced both sets of control masks.

| Breakfast box logical results | Seed 42 pooled / mean | Seed 7 pooled / mean |
|---|---:|---:|
| Before | 87.018 / 81.767% | 84.110 / 77.391% |
| Learned | 87.034 / 82.457% | 84.121 / 77.869% |
| Direct | 87.043 / 82.667% | 84.137 / 78.292% |

The [shared comparison](SITE_INVENTORY_TOTALS.md) tracks the learned option because the research question concerns learned component relationships. Change `--origin learned` to `--origin direct` for the control or omit the option to disable the check. The shared figures use paired replays with the original per-photo counts for unchanged predictions. Fresh integrated verification before the [missing ingredient experiment](SITE_DEPLETION.md) matched the predicted, annotated and overlapping pixel counts on all 275 photos at both seeds. Omit `--depletion learned` to reproduce this stage.

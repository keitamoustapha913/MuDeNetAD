# Why did the inventory alarm flag healthy trays?

The [matching experiment](BAG_FLOW.md) flagged 54 of 138 good pushpin trays.
It used the largest one-to-one matching cost among 69 good validation photos
as the threshold. On validation photos the median cost was 0.06648 and the
95th percentile was 0.08455. On healthy test trays the median was 0.08134
and the 95th percentile reached 0.11169. The 0.08716 threshold therefore
failed to cover much of the normal variation in the test set.

## What changed in this comparison?

Only the whole-photo alarm changes. The outline still comes from the same
shared convolutional network trained to find artificial replacements using
fixed-position costs. The two seeds affect the outline. They share the alarm.
The archive check compares the original configuration against the earlier
experiment, including all reported scores for each product and seed.

Each 16 by 16 grid cell has six measurements, the three color means and
three within-cell standard deviations. We tested the following changes
before choosing a reference photo and matching patches.

* Centering subtracts each measurement's average over the photo.
* Balancing rescales the color means to a common photo average of 100 and
  applies the same channel gains to their standard deviations.
* Grayscale averages the three means and separately averages the three
  standard deviations. This gives two measurements and approximates grayscale.
* Principal component analysis (PCA) learns combinations of measurements from
  reference photos. It keeps the fewest directions sufficient to capture 95%
  or 99% of reference variance. The same rule applies to every product.

The matching library excludes the 160 normal photos reserved for the neural
network's scales and training examples. Each configuration sets its threshold
from its own normal validation scores. No test photo enters the reference
library or the cutoff calculation. Inspection of previous benchmark failures
motivated the comparison.

## Results across five products

| Alarm input | Healthy trays flagged / 138 | All healthy photos flagged / 575 | Logical image AUROC | Mean logical Dice, seed 42 / 7 |
|---|---:|---:|---:|---:|
| Original | 54 | 58 | 76.18% | 11.91% / 13.35% |
| Centered | 19 | 25 | 77.32% | 12.10% / 13.49% |
| Balanced | 14 | 16 | 76.17% | 11.62% / 12.97% |
| Grayscale | 2 | 10 | 72.13% | 10.09% / 11.33% |
| PCA 95% | 9 | 14 | 75.80% | 11.56% / 12.86% |
| PCA 99% | 9 | 16 | 75.62% | 11.57% / 12.91% |

AUROC and per-photo Dice are averaged equally over products. Centering
improved both averages and removed 33 false alarms overall, although it
introduced four on breakfast boxes and one on connectors. Pushpin Dice
fell from 5.43% to 3.03% at seed 42. Grayscale produced the fewest alarms
but reduced connector AUROC from 81.61% to 61.32%. The PCA thresholds both
selected three directions for pushpins. Suppressing color information
indiscriminately risks losing the signal needed to check part identity.

## Controlled color changes

We multiplied selected color means and their standard deviations by 1.02
on all 305 good validation grids, keeping positions and contents fixed.
These synthetic changes act on the measurements after image resizing.
The original validation thresholds stay fixed for each representation.

| Alarm input | All channels increased | Blue and green increased | Red increased |
|---|---:|---:|---:|
| Original | 10 | 35 | 34 |
| Centered | 7 | 14 | 4 |
| Balanced | 2 | 3 | 1 |
| Grayscale | 12 | 4 | 2 |
| PCA 95% | 13 | 13 | 7 |
| PCA 99% | 13 | 18 | 9 |

The original rule flagged 15 of 69 healthy validation trays after a 2%
red gain. Centering reduced this to one. This establishes that a color
shift alone can trigger the detector. It cannot establish how many real
false alarms had this cause. Balancing should cancel uniform gains in
exact arithmetic. Small numerical differences near the strict validation
maximum can still change a decision.

Centering is the stronger starting point for the experimental matcher.
Its localization remains far below the five-product inspector. These
experiments leave that inspector and its reported scores unchanged.

## Reproduce

Pass the five product directories as shell arguments. The first command
trains the shared network twice. The second runs the controlled changes.
The third summarizes the archived five-product results.

```bash
python -m normal_parts.bag_shift_check "$@"
python -m normal_parts.bag_gain "$@"
python -m normal_parts.bag_shift_results
python -m unittest tests.test_bag_shift
```

The two JSON files contain product summaries and validation statistics.
Recreating individual predictions requires the original images.

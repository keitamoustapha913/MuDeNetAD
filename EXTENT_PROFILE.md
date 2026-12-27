# Does the other end of the part support a length warning?

The [first length network](EXTENT_SETS.md) inspected only the start of each candidate. A good start could support a bad measurement when an outline broke up or extended into another object. We tested how much the opposite end helps. The original, unchanged scan across five products proposed a pair only for bags.

## Learning from normal outlines

We used recurring lengths to propose training examples and kept positives supported by at least three nearby outlines at both ends. Two additional networks scored candidates.

* The whole-profile network sees a strip stretched to a common width. Some negative examples show the same strip measured too short or too long. Sampling clips at the available crop boundary. Very long proposals can therefore lose context.
* The endpoint network sees two windows facing inward, one at each end. In some negative examples the second window is shifted six samples into the part.

Both also see competing proposals as negatives. These are automatically assigned labels and can be wrong. The networks share the same proposals and normal photos. Their errors can be correlated.

Each network compares its leading pair with its best explanation using normal lengths. For the vote, a warning requires positive confidence and a nonempty predicted area. All three methods preserve the same earlier round-part warnings. We count methods raising a warning on a photo, without requiring their outlines to intersect. When enough methods agree we use the whole-profile outline if available, then the original outline. This decision reads only predicted areas. We investigated these rules after seeing benchmark results.

## What changed on screw bags?

Each cell shows seeds 42 and 7. Dice is in percent. There were 137 logical defects and 122 healthy bags.

| Check | Logical pooled Dice | Mean logical Dice | Complete misses | Healthy bags flagged |
|---|---:|---:|---:|---:|
| Earlier length check with validation maximum | 67.09 / 66.56 | 41.60 / 41.11 | 47 / 57 | 9 / 3 |
| Original start with positive confidence | 66.93 / 66.30 | 42.76 / 42.77 | 39 / 44 | 20 / 18 |
| Whole profile with positive confidence | 67.13 / 66.34 | 44.17 / 41.65 | 41 / 47 | 7 / 11 |
| Endpoints with positive confidence | 67.12 / 66.30 | 42.15 / 39.98 | 44 / 50 | 6 / 11 |
| At least two votes | 67.16 / 66.39 | 43.72 / 41.36 | 42 / 47 | 5 / 7 |
| Three votes | 67.21 / 66.47 | 42.67 / 39.94 | 49 / 55 | 2 / 2 |

Relative to the earlier calibrated detector, unanimity recovered six logical cases at each seed but lost eight and four. It removed seven and one false alarms without adding any. Only one of the four remaining healthy warnings across both runs originated from length checks. The other three came from the earlier round-part stage. The whole-profile network alone with the validation maximum missed 57 and 76 logical cases. A strict cutoff trained on a small validation set was sensitive to the random seed.

The unanimous vote reached 2.84% and 2.40% structural Dice and 61.55% and 60.88% combined Dice. These experiments lack a dedicated surface detector. Neither rule replaces the five-product detector. The underlying mechanisms still assume a pair, use hand-designed proposals and rely on a separately saved round-part check. Blind generalization remains untested.

## Reproduction

Retraining all three variants at both seeds reproduced every saved bag record exactly, including validation scores and per-image overlap counts.

The first three commands train on good examples and regenerate the three archives. The fourth replays the votes from predicted areas and evaluates against the saved intersections. The two seed runs share photos.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m normal_parts.extent_sets_check "$JUICE" "$BOX" "$BAG" "$PINS" "$CONNECTORS"
python -m normal_parts.extent_profile_check profile "$JUICE" "$BOX" "$BAG" "$PINS" "$CONNECTORS"
python -m normal_parts.extent_profile_check tips "$JUICE" "$BOX" "$BAG" "$PINS" "$CONNECTORS"
python -m normal_parts.extent_vote
python -m unittest tests.test_extent_profile tests.test_extent_sets tests.test_peak_set
```

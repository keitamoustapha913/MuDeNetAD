# Which item explains an unusual arrangement?

On breakfast box 024, an extra fruit obscures another one. The detector still counted three landmarks and marked the whole fruit compartment. The [preceding experiment](SITE_STABLE_TEXTURE.md) covered 24,796 of 28,275 annotated pixels on this photo at seed 42, but the predicted area was 91,072 pixels. We investigated whether the arrangement of the visible objects could tell us where to look.

## Learning the spatial expectation

We reuse the landmark positions found on normal training photos. We keep sets inside the learned compartment and match every query to every training arrangement using one-to-one minimum squared distance assignment. This prevents two observations from claiming the same position. It also removes dependence on the order in which the detector lists objects.

We average the Euclidean distances to the five closest arrangements. The largest validation distances were 23.21 and 18.88 pixels at seeds 42 and 7. Photo 024 scored 30.31 and 31.16. We act only when the incoming warning has the area of the full compartment, the expected number of landmarks is active inside it and the score exceeds the validation maximum. Equal area is only a proxy for an unchanged mask.

## Which component should be marked?

The geometric selector picks the largest root mean square position error among the matched arrangements. We also trained a neural selector by displacing one random landmark in each normal training layout by a quarter to one learned radius. We excluded the source layout from its own comparison. Each candidate gets three features.

* Its error in the five closest complete arrangements.
* Its error when allowed to match an individual position independently.
* Its error in arrangements chosen to explain the remaining items.

On 62 validation layouts we simulated a fresh displacement per photo with seed 123. We evaluated item selection on all 62, including changes below the alarm limit. The geometric selector chose the displaced item 62 times in each run. The network chose it 61 times in each run. Both selected the same item on the real photo. We retained the simpler geometric rule as the reported method. This test supplies no evidence that the extra network improves selection.

## Fitting the boundary

The original detector estimated a center near (223, 243) and a radius of 64 pixels. Around that center we search offsets up to half a radius on each axis and radii from 0.7 to 1.8 times the learned size. We compare colors three pixels inside and outside each circle at 128 angles. The strongest average contrast gives a center near (223, 263) and a radius of 94. The circle assumption and search settings are engineered. They could fail for an irregular object or a strong nearby edge.

## Results and sensitivity

Pairs show seeds 42 and 7. Both Dice columns are percentages.

| Method | Pooled structural Dice | Mean Dice per damaged box |
|---|---:|---:|
| Incoming | 84.076 / 83.140 | 42.311 / 42.077 |
| Mark a disk at the original scale | 85.572 / 84.614 | 42.543 / 42.310 |
| Neural selection and fitted circle | 86.155 / 85.206 | 42.937 / 42.704 |
| Geometric selection and fitted circle | 86.155 / 85.206 | 42.937 / 42.704 |

Only photo 024 changed. The new outline had 27,729 pixels, including 27,423 correct pixels in both runs. Complete structural misses stayed at 33 and 32 of 90. No healthy or logical predictions changed. The other four products were unchanged.

The improvement depends entirely on this one correction. Excluding 024 from both methods gives identical pooled structural Dice of 85.916% and 84.946%. The minimum after omitting any one breakfast-box photo is 85.390% and 84.385%. The second run's full-benchmark pass is fragile. Development used benchmark feedback. This result cannot establish generalization or reliable localization on individual products.

## Verification

We reused upstream models and predictions, reloaded photos, redetected landmarks and refit the selector. All four comparisons reproduced their per-photo counts. We checked class, annotation area and overlap bounds for 1,568 photographs per seed. Use the [five dataset roots](SITE_SWAP_INVENTORY.md#reproduction) in the documented order.

```bash
python -m normal_parts.site_set_route "${roots[@]}" --layout-vote
python -m unittest discover -s tests -p test_site_layout_vote.py
```

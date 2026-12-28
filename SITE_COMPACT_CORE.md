# Is a component missing or is its opening blocked?

A damaged part can look unfamiliar enough that the inventory predictor reports a missing part and highlights almost the entire package. For seed 42, nine damaged screw bags received warnings larger than 120,000 pixels each after the partial component and unseen color checks. Even a warning that overlaps the defect can have very low Dice when most of it covers healthy material.

## Learning from normal parts

The optional `--interior` experiment uses the existing mobile inventory detector. It ranks candidate crops in each healthy image and uses its learned count to separate likely parts from other patches. On the median of likely parts it looks for an enclosed dark area containing the center. A crop without this structure is ineligible. This is an engineered shape assumption. Neither the location in the original image nor the size of the opening is supplied.

Two networks see different portions of the same 24 by 24 crop.

* The first learns whether a part is present using only pixels outside the entire opening. Training labels come from the ranking.
* The second sees everything except the inner portion of the opening and predicts the hidden intensities. It minimizes absolute error on likely healthy parts. The inner portion is obtained by eroding the opening with a five by five square.

A broad warning must exceed the area of one crop per expected part. For these warnings only, the combined check first tests whether the existing [color detector](SITE_COLOR_DENSITY.md) finds a strong local stain. Otherwise a part must have positive exterior classification and mean excess brightness above twice the largest positive residual on healthy training and validation crops. The prediction covers the learned opening. A true absence can also produce a large prediction error, which is why the exterior check matters.

The margin and shape assumptions reflect exploratory work on benchmark failures. This experiment tests a limited type of damage and does not address broken screws or general surface damage.

## Reproduction

```bash
python -m unittest tests.test_site_compact_core tests.test_site_partial_component
python -m normal_parts.site_compact_core_check "$BAGS"
python -m normal_parts.site_inventory_check "$BAGS" --partial --local --unseen --interior
```

The comparison command evaluates the original masks, the learned check alone, color alone and both checks on the same images for each training seed. The two controls change only the treatment of broad warnings. The original predictor already checks unseen colors on empty masks.

## Paired replay on all 341 bags

We reused each seed's saved-in-memory incoming masks and fitted the two networks on that seed's healthy candidates. The comparison covers 122 healthy, 137 logical and 82 physically damaged photos. Healthy warnings contribute to the pooled denominator.

| Seed | Broad warning review | Structural Dice | Mean per damaged photo | Combined Dice |
|---|---|---:|---:|---:|
| 42 | None | 3.124% | 15.662% | 80.927% |
| 42 | Learned opening | 3.480% | 16.499% | 81.666% |
| 42 | Color | 4.287% | 18.248% | 83.122% |
| 42 | Both | 4.981% | 19.084% | 83.902% |
| 7 | None | 3.571% | 15.452% | 82.527% |
| 7 | Learned opening | 4.072% | 16.286% | 83.378% |
| 7 | Color | 4.574% | 17.923% | 84.841% |
| 7 | Both | 5.543% | 18.758% | 85.742% |

Only four damaged photos changed per run. The learned check reduced the warning on 071 from 134,274 and 163,934 pixels to 692 and 698. Both smaller outlines included all 364 annotated pixels. The evidence for that check comes from a single real example. Color narrowed warnings on 041, 046 and 048 for seed 42 and on 041, 056 and 057 for seed 7.

No healthy or logical mask changed. Logical Dice remained 88.882% and 90.220%, with 10 and 5 healthy alarms respectively. Complete structural misses stayed at 47 and 46. The experiment improved outlines without recovering a missed defect.

After both checks, five large warnings accounted for 634,567 of 699,217 false-positive pixels in the structural evaluation for seed 42. Four accounted for 591,787 of 654,557 for seed 7. Both runs still highlighted most of bags 017, 024, 037 and 038. On 037 both runs found the expected count and then rejected the combination. On 024 the initial compact inventory was correct and the later elongated part check raised the alarm. This distinction matters when choosing which predictor to improve next.

## Fresh verification

A separate run of the comparison command refitted the inventory and the review networks from disk. It reproduced every aggregate in the paired replay table at both seeds, including the four changed photos per seed. The next [endpoint experiment](SITE_BARE_ENDS.md) starts from the combined review.

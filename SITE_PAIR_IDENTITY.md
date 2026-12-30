# Can the other part reveal an incorrect inventory?

The [patch classifier](SITE_PATCH_TYPICAL.md) missed all 137 logical screw bags. The separate [inventory detector](SITE_INVENTORY_DAMAGE.md) already overlapped 85 / 84, but it combined evidence across long objects before checking whether each type was present. A photo can contain two perfectly normal parts of the same length and still have the wrong inventory. We tested whether learning separate identities would recover more individual defects.

## Learning without manual type labels

The existing discovery step found lengths of 56 and 82 pixels in reduced images. It selected 223 healthy training bags containing two clear examples. Only screw bags passed the length discovery criterion across the five products. No product names or supplied object coordinates enter this decision.

The [pair review](normal_parts/site_pair_identity.py) searches the predicted part probabilities at five-degree intervals for two largely disjoint rectangles. Their width comes from the median thickness of the training regions. The review examines each proposed part in two ways.

* The first network sees a grayscale image aligned to a median healthy template. It measures contrast between the center and sides and brightness variation at 48 points along the part.
* The second sees the two probability maps produced by the earlier length network. It averages across the width, then folds each profile around the middle so either direction gives the same measurements. It does not receive the selected length or search score directly.

Each network gives each member a number between zero and one. For a healthy pair we encourage those numbers to sum to one. A second loss encourages confident predictions near zero and one. Otherwise two guesses of one half can satisfy the count constraint. The numbers can reverse meaning between runs. Both networks standardize features using healthy training pairs and train a 24-unit hidden layer for 250 updates. The assumption of one member of each of two types is built into this objective.

An absolute deviation from one greater than 0.5 triggers a conflict. The strict variant requires both networks to agree and both template correlations to exceed 0.6. Either member might be wrong. We highlight the interval between the two learned ends on both candidates, with width 80% of the estimated thickness. Only empty incoming masks can change. The search, confidence threshold and warning shape are engineered. Both views share proposals and are statistically dependent.

## Results across 341 bags

Pairs give seeds 42 and 7. Pooled scores include healthy alarms. The mean gives each of the 137 logical photos equal weight. A hit means at least one correctly highlighted pixel. Rows follow command output order.

| Review | Logical Dice (%) | Mean logical Dice (%) | Logical hits | Healthy alarms / 122 | Structural Dice (%) | Combined Dice (%) |
|---|---:|---:|---:|---:|---:|---:|
| Incoming inventory | 89.701 / 84.393 | 46.837 / 44.888 | 85 / 84 | 5 / 5 | 7.708 / 8.562 | 86.388 / 81.466 |
| Repeated template length | 89.561 / 84.102 | 66.659 / 63.873 | 121 / 120 | 39 / 47 | 6.948 / 7.458 | 86.063 / 80.917 |
| Grayscale network | 89.921 / 84.502 | 67.700 / 64.061 | 122 / 119 | 21 / 23 | 7.307 / 7.790 | 86.433 / 81.321 |
| Grayscale and repeated length | 89.951 / 84.521 | 65.122 / 61.697 | 117 / 114 | 16 / 19 | 7.635 / 8.066 | 86.562 / 81.419 |
| Grayscale and confidence | 89.971 / 84.697 | 66.053 / 62.547 | 119 / 115 | 16 / 12 | 7.556 / 8.425 | 86.551 / 81.661 |
| Grayscale, confidence and repeated length | 89.979 / 84.698 | 64.008 / 61.032 | 115 / 112 | 13 / 10 | 7.816 / 8.612 | 86.646 / 81.714 |
| Both networks | 90.078 / 84.661 | 66.280 / 59.473 | 119 / 109 | 8 / 8 | 7.963 / 8.491 | 86.759 / 81.602 |
| Both networks and confidence | 90.089 / 84.736 | 65.166 / 59.473 | 117 / 109 | 6 / 5 | 8.029 / 8.849 | 86.781 / 81.790 |

The strict review newly overlapped 32 / 25 logical photos with mean Dice of 78.47 / 79.93% on those additions. It introduced one / zero healthy alarms. Mean combined Dice on all 219 defective bags rose from 33.231 / 31.007% to 44.966 / 40.405%. It recovered one damaged bag per run but also placed two new warnings outside the physical damage in the second run. Structural performance remains far below target. This standalone inventory test is separate from the five-product hybrid detector.

## Reproduction

Set the [five dataset roots](SITE_SWAP_INVENTORY.md#reproduction) in the documented order.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python -m normal_parts.site_erased_inventory --identity "${roots[@]}"
python -m unittest tests.test_site_pair_identity tests.test_site_inventory_damage tests.test_site_erased_inventory tests.test_site_length_masks tests.test_site_contrast_inventory
```

The two identity models were refit from cached length maps. All predicted areas, reference areas and overlaps matched the prototype for all eight variants on all 341 photos at both seeds. Benchmark observations informed design choices. This is a retrospective test.

## Do the learned identities transfer to held-out healthy pairs?

On 34 of 60 validation photos the earlier discovery procedure found one clear example of each length. We assigned the two proposals to the two automatically labeled centers by minimum total distance. We then combined each predicted short-member score with the corresponding score from the preceding photo, wrapping around. We repeated this with long members. These are simulated score pairs. No image was edited. The counts measure individual classifier responses before agreement, template confidence or incoming-mask checks.

| Network | Intact pairs flagged / 34 | Short swaps flagged / 34 | Long swaps flagged / 34 |
|---|---:|---:|---:|
| Grayscale | 6 / 7 | 32 / 28 | 28 / 22 |
| Probability profile | 1 / 8 | 34 / 27 | 32 / 24 |

Both networks responded more often to repeated lengths than to intact pairs. The second initialization had substantially worse separation. The selection of easy pairs and the shared upstream detector limit what this check establishes. The learned split remains unreliable on some healthy examples.

## Fresh verification and remaining misses

A separate run from the five dataset roots reproduced the eight rows above at both seeds to the displayed precision. It started before the optional validation printout was added. The validation function was separately rerun on cached fields and reproduced the swap counts. The discovery fractions were 3.57% for juice, 25.42% for breakfast boxes, 68.33% for screw bags, 1.67% for connectors and 0% for pushpins. Only bags exceeded 50%.

To isolate sensitivity to initialization we kept the incoming predictions, length maps and proposals fixed and swapped the seed passed to both identity networks. With upstream seed 42, changing the identity seed from 42 to 7 left 32 new logical warnings. With upstream seed 7, changing the identity seed from 7 to 42 raised 25 warnings to 26. These counts measure new warnings, without requiring correct overlap. The seed dependence here appears to come mainly from upstream processing. This comparison does not isolate a particular upstream layer.

To estimate the limit of adjusting the final decision alone, we generated both possible end intervals even when the networks would reject them. Of 49 / 51 logical photos with empty incoming masks, the proposed intervals could touch 46 / 45 defects. With the 0.6 confidence requirement that fell to 40 / 37. The strict result recovered 32 / 25. This is a retrospective upper bound using annotations exclusively for analysis. Even perfect decisions among the eligible intervals would leave 12 / 16 logical photos without overlap, including earlier nonempty warnings at the wrong location.

Finally, using the tenth percentile of the weaker template match on healthy validation bags in place of 0.6 retained 117 / 109 logical hits and 6 / 5 healthy alarms. Structural Dice was 8.029 / 8.715%. The threshold alone does not explain the gap between runs.

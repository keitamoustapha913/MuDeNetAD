# When the network follows a nearby part past the true tip

After the [direction correction](SITE_PROFILE_DIRECTION.md), the two runs disagreed on three logical screw bags. In each case the run that missed the defect had fewer warnings among the four reflected views. The vote count measures agreement about whether anything is wrong. It cannot tell us whether the outlines agree.

## Looking from another angle

We transposed all 60 validation and 341 test images and repeated the four reflections using the existing endpoint selector. The missed run on 027 still had only two votes. On 052 it had none. On 098 all four views now warned, but the selected outline missed every annotated pixel. We discarded this approach.

## Testing what caused the measurement

A nearby compact part can look like a continuation of an elongated one. On 027 and 098 the network's evidence for the shaft fell near the actual tip and then rose again over the next part. The cumulative score put the tip between the two usual lengths.

The [optional review](normal_parts/site_profile_interference.py) asks how much of that length depends on other parts. It uses the compact detector's learned scale and centers and the elongated detector's two normal length estimates. It considers a photo when at least two reflected views warn, the compact inventory is complete and exactly one length falls between the two normal ranges. The uncertain tip must fall within a detected compact region.

We copy the aligned strip and replace pixels belonging to compact regions with the strip's median brightness. We ask the same endpoint network to measure it again. If the result is a short component or shorter, we pass the revised pair through the existing learned inventory predictor and normal validation thresholds. We keep only nonempty localized revisions. The original vote counts, control predictions and priority of compact inventory alarms stay intact.

This reuses the idea of [hiding nearby components](SITE_OCCLUSION.md) in a different pipeline. The eligibility rules and tolerance of one sixth of the normal length gap remain engineering choices. The two neural models learned from healthy examples, and test errors informed the design.

## Observations

In the second run the usual short and long endpoints were near columns 58 and 86. On 027 the uncertain measurement fell from 75 to 56. This exposed two short components where a long one was expected. On 098 the measurement fell from 69 to 42, exposing the missing interval of the short component.

| Logical bag | Seed | Old Dice | Predicted pixels | Annotated pixels | Overlap | New Dice |
|---|---:|---:|---:|---:|---:|---:|
| 027 | 7 | 0% | 2,183 | 2,877 | 2,083 | 82.33% |
| 098 | 7 | 0% | 691 | 847 | 634 | 82.44% |

Only these two rows changed in a replay of 341 bags with cached upstream models and observations. We compared predicted areas and overlap, which cannot establish complete mask identity.

The color, coating, edge, faint part, insert, gap and tint reviews retained these counts. Neither run proposed a change on the 60 healthy validation photos or the 122 healthy test bags. The final implementation streams the original masks, checking the vote threshold when applying a revision. Recomputing the candidate list before that vote check gave exactly the two revisions above.

Replacing those two rows in the previous replay gives the following estimates for seeds 42 and 7. A fresh five-product fit of this option remains outstanding.

| Measure | Before | With competing parts hidden |
|---|---:|---:|
| Logical bags with overlap out of 137 | 136 / 135 | 136 / 137 |
| Mean logical Dice per defective bag | 79.689 / 80.113% | 79.689 / 81.316% |
| Mean combined Dice per defective bag | 79.657 / 79.679% | 79.657 / 80.432% |
| Five-product logical Dice, pooled | 90.492 / 90.078% | 90.492 / 90.086% |
| Five-product combined Dice, pooled | 90.175 / 89.713% | 90.175 / 89.720% |

The remaining missed bag is 052 at seed 42. Each reflection located three separate centers. After matching just the two highest ranked detections and choosing a third observation independently, all three selected centers fell within seven pixels of one another. The next question is whether joint matching can preserve distinct component identities across views.

## Reproduction

Use the [five dataset roots](SITE_SWAP_INVENTORY.md#reproduction) and compare with `--profile-direction`.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python -m normal_parts.site_set_completion_check --profile-interference "${roots[@]}"
python -m unittest discover -s tests -p 'test_site*.py' -q
```

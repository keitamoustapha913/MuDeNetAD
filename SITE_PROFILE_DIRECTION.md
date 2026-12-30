# Which way does a component point?

In screw bag 110 the two screw heads sit close together. Both original predictions followed the long screw twice. The short screw points left. Its missing tip covers 880 annotated pixels. The two warnings covered 1,687 and 1,696 pixels, all in the wrong place.

## Learning direction from healthy contours

The [direction model](normal_parts/site_profile_direction.py) learns from 163 normal photos with reliable pairs of endpoints. Each pair supplies the direction from the attachment toward the far end. For each attachment we compare 120 rotated crops, spaced three degrees apart. A small neural network scores the crops using contrast across the component. We give nearby angles partial credit and randomly shift and reflect the strips during training.

The first version used raw brightness. On 110 it picked the neighboring component at seed 7. After removing the mean brightness of each column and adding transverse shifts during a longer fit, the two runs chose 180 and 177 degrees. Both estimated 39 occupied columns on the short part, against 58 expected.

The existing endpoint network measures the newly aligned strips. We project the missing interval using the transverse extent of healthy silhouettes. The overlap check, tolerance and the assumption of two distinct lengths remain engineered. The network receives no product names or fixed image positions.

## When to leave the existing decision alone

The [integration](normal_parts/site_profile_views.py) only considers unresolved warnings with a single path crossing another attachment. It preserves confirmed pairs, compact inventory decisions, strong third detections and earlier specialized replacements. The other component must still match the longer normal length. The new paths must be separate, and the shorter component must end early.

Running the proposal alone would have marked 472 incorrect pixels in a previously empty structural prediction at seed 42. The integrated version preserved that empty prediction. The underlying defect remains missed.

## Replay

We trained the direction network twice and replayed all 341 bags with cached upstream models and observations. Only logical photo 110 changed in predicted pixel count or overlap. Counts alone cannot prove identical masks elsewhere.

| Seed | Predicted pixels | Overlap | Earlier Dice | New Dice |
|---|---:|---:|---:|---:|
| 42 | 814 | 691 | 0% | 81.58% |
| 7 | 816 | 714 | 0% | 84.20% |

The faint part, insert, gap and tint reviews retained these counts. Other downstream checks see the same nonempty, small-area decision. Substituting these counts into the [previous five-product replay](SITE_MISPLACED_TEXTURE.md) gives the following estimates. Pairs show seeds 42 and 7.

| Measure | Before | With learned direction |
|---|---:|---:|
| Bags with logical overlap out of 137 | 135 / 134 | 136 / 135 |
| Mean logical Dice per defective bag | 79.093 / 79.498% | 79.689 / 80.113% |
| Pooled logical Dice across five products | 90.486 / 90.073% | 90.492 / 90.078% |
| Mean combined Dice per defective photo across five products | 74.833 / 74.278% | 74.915 / 74.363% |

These are retrospective estimates. The design benefited from seeing a benchmark failure. A fresh five-product fit of this option remains outstanding.

## Check on held-out healthy directions

We set aside every fifth selected training photo starting with index zero and refit both direction estimators on the remaining 130. We used the same reference scale and contour-derived centers for both methods. We measured circular error against the 66 held-out contour directions.

| Estimator | Mean angular error | Within six degrees |
|---|---:|---:|
| Compact template | 3.09° | 59/66 |
| Network, seed 42 | 3.51° | 59/66 |
| Network, seed 7 | 2.53° | 62/66 |

Neither method reversed a direction by more than 90 degrees. The healthy examples show mixed results and do not establish superiority on crowded scenes. They test direction in isolation, using inferred targets and known centers.

## Reproduction

Use the [five dataset roots](SITE_SWAP_INVENTORY.md#reproduction). Compare against the same command with `--misplaced-texture`.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python -m normal_parts.site_set_completion_check --profile-direction "${roots[@]}"
python -m unittest discover -s tests -p 'test_site*.py' -q
```

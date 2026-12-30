# Finding a screw tip when the initial direction is unreliable

On logical bags 022 and 037, the first run placed the tip of one screw before the point where its head had been detected. On 037 the second run followed a path across the other screw's head. These measurements produced large warnings in the wrong places.

## Learning direction and length together

The [endpoint search](normal_parts/site_endpoint_search.py) uses 163 healthy training bags with two reliable contour segments each. The same contour groups supply the typical lengths. No defective examples or annotated tips enter the network fit.

For each of 326 training components we sample nine strips through its detected head, spaced three degrees apart and spanning 12 degrees either side of the contour direction. A convolutional network scores every combination of angle and endpoint column. The training target is a soft peak at the contour direction and the typical endpoint of that length group. Nearby angles and columns receive some credit.

At inference, the existing direction network gives an initial direction. The new network looks for the strongest endpoint among the nine nearby angles. We reconsider an existing unresolved warning only if one initial measurement stops at or before its anchor or crosses the other anchor. We require both new lengths to match the reliable partner's length class. We preserve the partner's original axis and replace only the ambiguous one. If the paths still cross an anchor or describe the same segment, we abstain.

A normal bag has two learned length groups. When both components fit the same group, either could be the substituted one. We highlight the interval between the two typical lengths on each axis. That inventory assumption and the decision about when to remeasure are still engineered.

## Controls

Applying the new measurements to every disputed length would have damaged reliable outlines, including bag 040 in the first run. Keeping the original partner axis raised 022 from 60.4% to 73.2% Dice relative to replacing both axes. With the same eligibility checks, the earlier endpoint model using just the direction network's best angle also achieved 73.2% on 022 and 62.1% on 037 in the second run. It did not recover 037 in the first run. These experiments used feedback from benchmark failures.

## Screw bag replay

We refit the endpoint network at seeds 42 and 7, reusing cached upstream detections. Across all 341 bags the new check proposed three replacements on two logical photos. It made no proposal on the 60 healthy validation bags.

| Logical photo | Seed | Previous Dice | New Dice | Predicted pixels | Annotated pixels | Overlap |
|---|---:|---:|---:|---:|---:|---:|
| 022 | 42 | 21.39% | 73.21% | 1,968 | 2,687 | 1,704 |
| 037 | 42 | 21.29% | 66.29% | 2,054 | 2,728 | 1,585 |
| 037 | 7 | 31.78% | 61.50% | 2,036 | 2,728 | 1,465 |

The second run on 022 remained at 33.31%. The detector measured a short segment without triggering either ambiguity condition.

## Five-product replay

We substituted these three changes into the [photo training replay](SITE_PROFILE_PHOTOS.md). Pairs show seeds 42 and 7. These are retrospective estimates pending a fresh evaluation.

| Measure | Previous | With endpoint search |
|---|---:|---:|
| Screw bag logical Dice, pooled | 92.210 / 92.291% | 92.285 / 92.304% |
| Mean logical Dice per affected bag | 80.650 / 82.006% | 81.357 / 82.223% |
| Five-product logical Dice, pooled | 91.584 / 91.523% | 91.609 / 91.527% |
| Five-product combined Dice, pooled | 91.161 / 91.016% | 91.183 / 91.020% |
| Mean combined Dice per defective photo | 76.501 / 76.176% | 76.599 / 76.206% |

Six and five of the 561 logical cases remain below 50% Dice. Physical damage results are unchanged.

## Reproduction

Use the [five dataset roots](SITE_SWAP_INVENTORY.md#reproduction) and compare with `--profile-photos`.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python -m normal_parts.site_set_completion_check --endpoint-search "${roots[@]}"
python -m unittest discover -s tests -p 'test_site*.py' -q
```

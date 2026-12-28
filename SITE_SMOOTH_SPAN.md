# When the usual surface texture disappears

On screw bag 062 the [incoming model](SITE_DIM_SPAN.md) marked the ends of a smooth metal shaft. It covered only 995 and 527 of 5,876 annotated pixels. The long surface between the ends had a consistent stripe of reflected light, with very little variation along its length. The detector could use that signal to recover the rest of the object.

## Finding an appropriate comparison

Scanning the whole photo also found smooth packaging edges. We collected the endpoints of reliable pairs of elongated parts from 166 normal training images. The convex hull of these endpoints defines the area where we consider candidate centers. A hull based on midpoints alone excluded a thin foreign object near the edge of this area.

We reuse the contour proposals and scale of the mobile inventory model. After aligning each candidate, we measure the average brightness change along its central strip and across it. The direct baseline divides the transverse change by one plus the longitudinal change.

For the learned comparison, a small neural network sees both log-transformed measurements. We train it to distinguish normal patches from copies in which each row has been blended with its mean, retaining a random 0–40% of longitudinal variation. Training uses 6,161 candidates from normal images. The score must exceed zero and the highest score on unmodified validation candidates.

## Preserving logical localization

An early experiment replaced warnings on logical cases 068 and 113 because the whole-package prediction happened to overlap a smooth region. Logical Dice fell to 87.03% and 88.50%. The final review requires a single candidate to explain more than half of the incoming warning. Among qualifying candidates, choose the one covering the most previously marked pixels. The texture score breaks ties. An empty warning remains empty.

## Results

Pairs show seeds 42 and 7 on the same 341 bags.

| Method | Structural Dice | Mean per damaged photo |
|---|---:|---:|
| Incoming | 69.531 / 68.517% | 61.103 / 60.048% |
| Direct ratio, best overlap | 71.547 / 70.803% | 62.216 / 61.326% |
| Neural score, union of overlapping candidates with majority coverage | 71.603 / 70.736% | 62.303 / 61.373% |
| Neural score, best overlap | 71.594 / 70.914% | 62.297 / 61.444% |

Only structural photos 062, 064 and 081 changed with the final review. On 062 the new mask covered 5,533 annotated pixels in both runs. The direct ratio also recovered 062 and 081. The additional neural gain came from 064. Its tighter mask lost some correct pixels at seed 42 while reducing excess area. Logical and healthy predictions were unchanged. Eleven of 82 damaged photos remain complete misses in both runs.

## Synthetic check

We also attenuated texture in all 952 aligned validation proposals. Each count below measures how many scores exceeded the maximum on the original proposals. These crops include repeated proposals for the same object. This tests the scoring mechanism alone, with no proposal search or prior mask requirement.

| Longitudinal variation retained | Direct ratio | Learned, seed 42 | Learned, seed 7 |
|---|---:|---:|---:|
| 75% | 1 | 5 | 22 |
| 50% | 1 | 140 | 186 |
| 25% | 107 | 530 | 565 |
| 10% | 457 | 610 | 621 |

For a fraction `f`, the changed patch is `f * patch + (1 - f) * patch.mean(axis=-1, keepdims=True)`. The perturbation follows the training objective. It does not establish sensitivity to unrelated real damage.

## Verification and limitations

Run the [inventory command](SITE_INVENTORY_TOTALS.md#reproduction) on screw bags omitting `--rim-color learned`, with `--smooth-span learned`, with `--smooth-span direct` and with the option omitted. Refitting the learned review on the existing fitted mobile models reproduced all 341 replay masks per seed. The other four products retain the previous counts.

The alignment, two measurements, synthetic changes, rectangular outlines and overlap requirement remain engineered. The test benchmark informed the choice of features and selection rules. This is a retrospective improvement on three examples.

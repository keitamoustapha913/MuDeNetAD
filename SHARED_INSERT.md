# Which object was added?

The [tip review](SHARED_SITE_TIP.md) found some damage on 74 / 75 of 81 pushpin photos, yet structural Dice was only 67.40 / 67.92%. Photos 046 through 064 accounted for 12,774 / 12,872 extra or missed pixels, over half of all structural pixel errors. On photo 047 the mask covered much of the normal pin beside an extra yellow piece. On 050 it covered only part of an unfamiliar metal object.

## Learn an insertion mask

We sampled compartments from every third healthy training photo, resized them to 64 × 64 and subtracted a median background. A small convolutional network learned to identify synthetic additions. We inserted soft rectangles and ellipses with different orientations, widths, textures and optional holes. Some colors came from healthy foreground pixels. One quarter of each batch remained unchanged. The network learned to predict the opacity of each addition.

The sum of predicted probabilities selects the most suspicious compartment. It must exceed the maximum on healthy validation photographs. A second training variant used more smooth, foreground-colored examples. It produced more healthy alarms. The two versions consume random numbers differently, so the comparison does not isolate color alone.

## Preserve the expected object

A stain can resemble a new object. We require enough foreground outside the proposed addition to account for at least two thirds of a typical healthy foreground area, measured from the first 32 training photos. This retained the earlier stain masks on 030, 034 and 039. Connected foreground can extend a prediction to a thin tip if the area grows by at most half. An existing warning at least twice as large as the network proposal takes priority over that proposal.

A separate comparison handles compact pieces with the same color as a normal item. We align healthy bodies, take their median silhouette and match rotated copies in the compartment with the most high-chroma pixels. After removing the best match, the remaining area must exceed the validation maximum. We outline the largest piece with a convex hull only when it fills over 80% of that hull and the earlier warning is between one and three times the hull area. This retains wide inventory warnings and avoids treating a second ordinary pin as a compact piece.

These are manually designed selection rules, chosen after inspecting benchmark errors. The model learns from healthy photographs. The results are retrospective. Only the pushpin collection qualified for the earlier array route. The default inspector stays unchanged.

## Measurements

Pairs show seeds 42 and 7. A hit means at least one pixel overlaps the defect. The two network-only controls use the same area guard and a 25% probability contour.

| Pushpin comparison | Pooled structural Dice | Mean per damaged photo | Hits out of 81 | Healthy alarms out of 138 |
|---|---:|---:|---:|---:|
| Previous inspector | 67.40 / 67.92% | 65.23 / 67.04% | 74 / 75 | 0 / 0 |
| Extra smooth training examples | 71.56 / 66.04% | 66.76 / 65.10% | 74 / 72 | 1 / 2 |
| Network alone | 72.36 / 73.46% | 67.30 / 69.77% | 75 / 76 | 0 / 0 |
| Silhouette subtraction alone | 73.98 / 74.61% | 68.26 / 70.09% | 74 / 75 | 0 / 0 |
| Network with foreground checks | 75.08 / 75.51% | 69.02 / 70.84% | 75 / 76 | 0 / 0 |
| Both methods | **81.83 / 82.25%** | **72.05 / 73.89%** | **75 / 76** | **0 / 0** |

Both runs changed the same 18 structural photos. On 047 the first run went from 639 correct pixels out of 1,932 predicted to 727 out of 793. On 050 it recovered 1,283 of 1,380 annotated pixels, up from 342. Only one extra photo gained any overlap. Most of the gain comes from more accurate outlines.

Across all five collections, pooled logical Dice remains 85.42 / 85.47%, structural Dice reaches 77.55 / 76.93%, and combined Dice reaches 84.76 / 84.73%. Mean structural Dice per damaged photo reaches 52.45 / 52.12%. The inspector overlaps 317 / 312 of 432 damaged photos. Eleven of fifteen pooled targets pass. The pushpin structural target is still above both runs.

## Reproduction

Use the repository vision environment. The shape comparison is deterministic. The selected network uses the original textured examples, identified by the control flag. The live comparison retrains the entire changed route and compares annotated area, predicted area and overlap per photograph.

```bash
set -eo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
root=.artifacts/five/pushpins
python -B -m normal_parts.shared_insert_check "$root" 0 --shape | gzip -9n | base64 > shared_explain.txt
for seed in 42 7; do
    python -B -m normal_parts.shared_insert_check "$root" "$seed" | gzip -9n | base64 > "shared_insert_$seed.txt"
    python -B -m normal_parts.shared_insert_check "$root" "$seed" --control | gzip -9n | base64 > "shared_insert_control_$seed.txt"
    python -B -m normal_parts.shared_insert_live "$root" "$seed"
done
python -B -m normal_parts.shared_insert_report
python -B -m unittest tests.test_shared_insert
```

For inference call InsertReview.learn(train, valid, seed) with healthy arrays and then predict(image).

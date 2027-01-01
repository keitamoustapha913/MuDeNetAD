# Which dark regions are real components?

The [enlarged part detector](CONTEXT_ZOOM.md) completely missed bag 075 in both runs. The annotated material averaged about 91 intensity levels across channels. On the other three large examples the mean was about 122 to 171. Inspection also showed an uneven reflection, an irregular outer boundary and a distinct dark opening. We used these test observations to design the experiments. All model fitting uses healthy photographs or synthetic changes to them.

## Separate lighting and shape checks

We added a random brightness gradient and varied contrast relative to the background while keeping the original training crops, placements and target masks. Selection used the same six checkpoints and unchanged validation exercise. The relit network missed 075 at seed 42. At seed 7 it highlighted 4,436 pixels elsewhere on that photograph. Its template-confirmed structural Dice with replacement reached 38.98% and 37.75%. The previous result was 38.18% and 41.44%. The data do not support adopting this change.

Next we filled the internal gaps in the learned healthy motif and subtracted the original footprint. A brightness comparison between the material and the gap found 063 and 078 but missed 075. We then used the directions of intensity changes along the gap boundary as a template. At each scale we compared that template with normalized image gradients. The strongest comparison had to exceed the highest healthy validation value. The geometry comes from the fitted motif. The choice to look for enclosed gaps, the scale range and the scoring rules are engineered.

## False alarms and alternatives

The boundary check returned five candidates across 341 test bags. On 075 it scored 0.65498 against a healthy maximum of 0.65401. The margin is small. A reflection in healthy photo 121 scored even higher. A shadow in logical photo 110 also passed, far from the annotated defect.

Excluding already detected components did not help. All five candidates were several learned radii from those centers. A convex hull around component centers from healthy training photos excluded the reflection by about 22 pixels. The shadow was about 30 pixels inside. This removed the healthy alarm but left an incorrect logical mask. Both checks are controls for the appearance experiment.

## Learning to reject misleading edges

The classifier sees 1,440 crops of automatically located components from 360 healthy training photos. The 360 strongest oversized edge candidates from those same healthy photos supply difficult negative examples. Each batch contains equal numbers from the two sets. We normalize brightness and contrast within each crop and average the classifier logits over quarter turns. A positive logit accepts the candidate. A warning only fills an empty prediction.

We compared side lengths of three and two times the learned motif radius, resampled to 17 by 17 pixels. For enlarged candidates we multiply both widths by 1.5. This matches the lower end of the search range and remains an assumption. The wider crop includes much of the exterior and the narrower one emphasizes the internal boundary. The neural network decides whether the crop resembles a healthy component. The proposed pixels still come from the scaled motif.

Pairs below give seed 42 and seed 7. Structural overlap counts photos with any correct pixels among 82. Healthy alarms count photos among 122. The table uses 341 test bags and compares against the previous confirmed scale review.

| Additional check | Structural overlap | Healthy alarms | Structural Dice | Mean structural Dice | Logical Dice |
|---|---:|---:|---:|---:|---:|
| None | 27 / 27 | 0 / 0 | 38.18 / 41.44 | 20.34 / 21.69 | 84.33 / 84.35 |
| Exclude known centers | 29 / 29 | 1 / 1 | 40.87 / 43.99 | 21.80 / 23.14 | 84.30 / 84.32 |
| Inside learned range | 29 / 29 | 0 / 0 | 41.31 / 44.46 | 21.80 / 23.14 | 84.31 / 84.33 |
| Wider classifier alone | 28 / 28 | 1 / 1 | 39.18 / 42.35 | 21.33 / 22.67 | 84.31 / 84.33 |
| Wider classifier inside range | 28 / 28 | 0 / 0 | 39.60 / 42.80 | 21.33 / 22.67 | 84.33 / 84.35 |
| Narrower classifier alone | 29 / 27 | 0 / 0 | 41.31 / 41.44 | 21.80 / 21.69 | 84.33 / 84.35 |

The wider classifier inside the learned range recovered 1,918 of 2,504 annotated pixels on 069 with 2,260 predicted. It preserved every logical and healthy prediction. The narrower classifier at seed 42 additionally found 2,265 of 9,439 annotated pixels in 075 with 2,280 predicted. Most of that defect remains unexplained. Seed 7 rejected both candidates.

## Two additional training starts

We repeated both crop sizes at seeds 13 and 31. With the spatial check, every wider model recovered 069 and rejected 075. The narrower model accepted both at seed 13 and rejected both at seed 31. This is a material instability. We also tested accepting a positive classification from either of two independently initialized networks after the spatial check. The original pair (42, 7) and the additional pair (13, 31) both recovered the same two defects. Which starts are paired matters. Pairing 7 with 31 would recover neither.

| Prior seed | Classifier seeds | Logical Dice | Structural Dice | Combined Dice | Structural overlap | Healthy alarms |
|---|---|---:|---:|---:|---:|---:|
| 42 | 42 and 7 | 84.33% | 41.31% | 83.62% | 29/82 | 0/122 |
| 7 | 13 and 31 | 84.35% | 44.46% | 83.69% | 29/82 | 0/122 |

These are optional checks on the same development benchmark. The pairing rule followed inspection of the earlier fits. No other category passed the existing mobile motif search. The stronger five-product hybrid results remain unchanged. The small number of new warnings, seed dependence and low margin on 075 preclude a generalization claim.

## Reproduction

Use the vision environment and the previous scale review counts. Core and edge records include the maximum healthy validation score and each above-limit proposal with its score and annotated, overlapping and predicted pixels. The range audit repeats edge detection, adding normalized distance to known parts, signed distance inside the hull, and candidate center coordinates. Identity checks refit on healthy photos and verify the archived edge score and area before classifying each candidate. The live comparison fits four narrow models together and scores both pairs on all previously empty photos.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
root=.artifacts/cross/screw_bag
python -B -m context_core_check "$root" | cmp - context_core_results.txt
python -B -m context_core_check "$root" --edge | cmp - context_edge_results.txt
python -B -m context_reach_check "$root" | cmp - context_reach_results.txt
python -B -m context_novel_check "$root" | cmp - context_novel_results.txt
for s in 42 7
do
    python -B -m context_light_check "$root" "$s" | cmp - "context_light_$s.txt"
done
python -B -m context_identity_check "$root" 3 | cmp - context_identity_results.txt
python -B -m context_identity_check "$root" 2 | cmp - context_identity_inner.txt
for width in 2 3
do
    python -B -m context_identity_check "$root" "$width" --extra | cmp - "context_identity_extra$width.txt"
done
python -B -m context_light_report
python -B -m context_identity_live "$root"
python -B -m unittest tests.test_context_light
```

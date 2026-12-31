# Distinguishing an empty region from individual missing parts

Breakfast box logical photographs 065 and 067 had the two largest logical pixel errors in the seed 42 baseline. Each was missing an entire compartment of fruit. The landmark detector correctly found no visible fruit, then drew separate expected fruit footprints. Gaps between those footprints left 29,338 and 29,232 annotated pixels uncovered.

## Learning from healthy photographs

The [optional reviewer](material_absence.py) discovers recurring regions of color using the average channel range of the healthy training photographs. It uses Otsu segmentation and keeps connected regions occupying at least 5% of the thumbnail. For each region it constructs two types of examples from the same healthy image.

* An empty example draws all values from the surrounding background.
* A partly or fully occupied example draws a random fraction between one quarter and all of its values from the region itself.

A small neural network reads nine quantiles of the color distribution. This lets it recognize evidence of remaining material even when most of the region resembles the background. The fit is discarded if it signals absence on any unchanged training or validation photograph.

At inspection time a larger empty region can extend an existing overlapping warning. The union preserves every pixel already flagged. It cannot raise an alarm on a previously clear photograph. The training range, color representation, minimum region size and union rule are engineered. A smaller or weakly colored object could still be mistaken for an empty region.

## Scope of verification

The [screen](material_absence_check.py) uses the archived final prediction areas from the [five-product baseline](MATERIAL_BOUNDARY_REVIEW.md). A larger proposal and a nonempty prior are necessary to change a prediction. Only 065 and 067 qualified among the 1,568 photographs at each seed. The screen refits the original landmark and vacancy models on healthy photos for eligible collections. It checks that each candidate has multiple missing landmarks and that the reconstructed mask area matches the baseline before combining the actual outlines.

An early exploratory landmark cache gave different areas. The results below use fresh fits. Matching summary counts cannot establish pixel identity with a later full pipeline stage. Full end-to-end verification is pending.

| Seed | Photo | Annotated pixels | Before hits / area | After hits / area | Before Dice | After Dice |
|---|---|---:|---:|---:|---:|---:|
| 42 | 065 | 84,934 | 55,596 / 55,596 | 73,991 / 78,780 | 79.12% | 90.39% |
| 42 | 067 | 84,828 | 55,596 / 55,596 | 73,235 / 78,780 | 79.18% | 89.52% |

Both predictions gained coverage at the cost of some false positives. This is a retrospective experiment motivated by benchmark errors. It evaluates a separate optional stage from the [material shift reviewer](MATERIAL_EVIDENCE.md).

## Reproduction

Use the paths from [the inventory setup](LIVE_INVENTORY.md). The last command in the loop runs the complete inspector with this review enabled.

```bash
python -B -m material_absence_check --refit "${roots[@]}"
python -B -m material_absence_controls "${roots[@]}"
for seed in 42 7
do
    python -B -m material_absence "$seed" "${roots[@]}"
done
```

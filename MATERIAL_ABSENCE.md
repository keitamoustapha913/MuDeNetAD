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
| 7 | 065 | 84,934 | 56,212 / 56,212 | 74,075 / 78,864 | 79.65% | 90.45% |
| 7 | 067 | 84,828 | 56,201 / 56,212 | 73,319 / 78,864 | 79.70% | 89.58% |

If the baseline final masks equal the reconstructed vacancy masks, this change alone projects breakfast logical pooled Dice from 91.54% to 91.87% at seed 42 and from 91.57% to 91.89% at seed 7.

Both predictions gained coverage at the cost of some false positives. This is a retrospective experiment motivated by benchmark errors. It evaluates a separate optional stage from the [material shift reviewer](MATERIAL_EVIDENCE.md).

## Checking whether a small remnant is mistaken for absence

The [controls](material_absence_controls.py) preserve a contiguous fraction of a healthy region from alternating sides. Other values come from the background of another validation image. The test operates on color fields. These are artificial interventions on calibration images, not independent defect measurements. A correct absence decision fires only in the first column.

| Model and seed | Empty | 12.5% retained | 25% retained | Half retained | Intact |
|---|---:|---:|---:|---:|---:|
| Original 42 | 304 | 268 | 44 | 0 | 0 |
| Original 7 | 304 | 261 | 39 | 0 | 0 |
| Remnant review 42 | 283 | 33 | 0 | 0 | 0 |
| Remnant review 7 | 294 | 34 | 0 | 0 | 0 |

Each column covers 307 region and image pairs. There were 124 breakfast regions, 54 bottle regions, 60 bag regions and 69 pushpin regions. No connector region qualified. The two breakfast regions within each photograph are correlated.

The original training examples scattered material randomly and always kept at least a quarter of the region in expectation. The optional remnant model uses random straight cuts at different angles, retaining between one sixteenth and all of the region. It adds high quantiles of local color averages to the original distribution. A preliminary unrestricted classifier missed both real vacancies at seed 7 despite perfect synthetic breakfast decisions. The revised model learns a monotone logistic score. Stronger foreground evidence cannot raise its absence score.

The revised fit reproduced both real vacancy improvements at both seeds. On breakfast controls with one eighth left, false absence decisions dropped from 124 to 2 at each seed. The tradeoff was concentrated on pushpins. Complete synthetic removals detected there dropped from 66/69 to 45/69 and 56/69. The original model remains available as the default. Neither model proves generalization beyond these collections.

## Reproduction

Use the paths from [the inventory setup](LIVE_INVENTORY.md). The last command in the loop runs the complete inspector with this review enabled.

```bash
python -B -m material_absence_check --refit "${roots[@]}"
python -B -m material_absence_controls "${roots[@]}"
python -B -m material_absence_controls --remnants "${roots[@]}"
python -B -m material_absence_check --remnants --refit "${roots[@]}"
for seed in 42 7
do
    python -B -m material_absence "$seed" "${roots[@]}"
    python -B -m material_absence --remnants "$seed" "${roots[@]}"
done
```

The [neighborhood comparison](ABSENCE_NEIGHBORS.md) investigates the loss of sensitivity to complete pushpin removals.

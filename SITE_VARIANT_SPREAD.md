# Learning where a material normally appears

The [motion inventory](SITE_MOTION_FOREGROUND.md) missed the same logical bottle defect at both seeds. The liquid on photo 098 matched the expected variant but extended well into a normally transparent region. A correct overall color and matching label did not establish that the material occupied the right area.

## Method

The optional `--variant-spread` check uses registered healthy photos and the motion detector's variant averages. The [material classifier](normal_parts/site_fill.py) learns colors from regions with large differences between variants. Regions with little variation supply background examples. The network sees color alone. We separately record every location where the network assigned more than half the probability to the matching material in any training image.

For an otherwise empty prediction, select the closest variant using its high-variation region. Look for its material outside the recorded area. A connected patch needs a three-by-three interior at quarter resolution to suppress thin registration errors. Fill the convex hull of the patch with the largest interior and require it to exceed the largest validation proposal. Undo the translation to recover the photo coordinates. The method assumes registration, multiple appearances and a compact extension. A convex hull can include unrelated pixels.

## What did the network contribute?

A control assigned each pixel to the nearest mean color among the learned variants and background, with the same spatial check. It marked only 320 of 10,263 defective pixels at either seed, for 6.05% Dice. The neural classifier marked 8,640 and 8,912 pixels, with 8,633 and 8,875 correct. The only changed prediction in the paired replay was logical photo 098. The three-by-three interior rule mattered. An earlier unfiltered prototype also flagged one healthy photo.

For a separate synthetic test run `python -m normal_parts.site_variant_probe ~/Downloads/juice_bottle`. On each registered healthy validation view, the probe copies a nine-by-nine patch from a high-variation location to an unseen location inside the learned silhouette. The control copies the same destination from another healthy view. The experiment evaluates the material check alone at quarter resolution.

| Seed | Material copies located | Mean patch Dice including misses | Control overlaps |
|---|---:|---:|---:|
| 42 | 52/54 | 95.52% | 0/54 |
| 7 | 52/54 | 95.43% | 0/54 |

There were only 21 and 9 eligible destination centers. These nearby placements are correlated. The validation images also calibrated the detector. This diagnostic and the single real correction cannot establish performance on independent products.

## Verification

Fresh training and evaluation reproduced [all 660 rows](site_variant_spread_counts.csv) of predicted area, annotated area and intersection on 330 bottle photos at two seeds. The corrected photo scored 91.34% and 92.57% Dice. Pooled logical Dice reached 86.911% and 87.057%. Healthy alarms remained 4 and 7 of 94. The [shared evaluation command](SITE_INVENTORY_TOTALS.md#reproduction) enables this option.

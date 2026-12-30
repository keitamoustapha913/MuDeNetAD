# Can an inspector discover a repeated part from brightness alone?

A screw bag may contain four small parts and still have the wrong mix. The [gradient method](PEAK_SET.md) looked for circular boundaries. The [material method](SITE_MOBILE_MATERIAL.md) looked for openings. This experiment asks whether ordinary contrast can supply candidate parts for a neural inventory model without either requirement. It runs separately from the [hybrid detector](FIVE_PRODUCT_PROGRESS.md).

## Discovery from healthy photographs

The [search](normal_parts/site_contrast_inventory.py) keeps the camera aspect ratio at half working resolution. Every twelfth training photo supplies up to 20 light or dark centers per polarity and scale. The search averages quarter turns of normalized crops and clusters them into 12 prototypes per setting. It tests five crop widths from 11 to 37 pixels. The search favors compact symmetric patterns and can miss long components.

Starting at the second training photo and sampling every sixteenth, we rank local correlation peaks. For each possible count from 2 to 19, compare the 10th percentile of the last included score with the 90th percentile of the first excluded score. Divide the difference by the remaining distance from the latter to one, floored at 0.01. Choose the largest gap across prototypes, scales and counts. A nonpositive gap ends the search for that collection. A positive gap permits further investigation even if the candidates turn out to be irrelevant.

| Collection | Width | Proposed count | Gap | Raw count agreement on healthy validation images | Neural count agreement, seeds 42 / 7 |
|---|---:|---:|---:|---:|---:|
| Screw bags | 23 | 4 | 0.3124 | 56/60 | 59 / 59 |
| Pushpins | 11 | 2 | 0.0310 | 58/69 | 55 / 39 |
| Juice bottles | 29 | 2 | 0.0473 | 49/54 | 54 / 54 |
| Breakfast boxes | 37 | 11 | -0.0105 | Rejected | — |
| Splicing connectors | 29 | 12 | -0.0034 | Rejected | — |

Agreement means the count matched the proposed count. Two peaks on a tray do not account for its fifteen slots. The search can select incidental details. Both tray fits failed a 95% validation check. Bottle counts were stable but the fine classifier assigned the same type to all candidates in the typical training set. We report diagnostics even for these failed proposals.

## Learning which parts go together

The [crop classifier](normal_parts/site_mobile_material.py) learns to recognize the top group against weaker matches. We calibrate its threshold using healthy validation images. A [second network](normal_parts/peak_set.py) favors confident, balanced binary assignments whose counts vary little across healthy sets. It receives neither part names nor coordinates. We also train it after shuffling parts across photographs. The two-group bias, scale choices, search rules and warning outlines are engineered.

The fine version uses all 576 brightness values after averaging quarter turns. We explored pooling widths 1, 2, 3, 4, 6 and 8 with and without contrast normalization on healthy validation bags. Averaging 3 by 3 blocks retained 64 values and gave a consistent two-and-two split on 58 / 59 of 60 photos, compared with 59 / 53 at full detail. Shuffling gave 28 / 12 with pooling. These comparisons reuse validation data for model selection.

## Screw bag localization

A missing type marks the area where healthy parts appeared. Extra parts mark the candidate locations. These broad warnings can overlap a defect without tracing it accurately. Each row gives seeds 42 / 7. Pooled Dice includes false positives on healthy photos.

| Method | Logical Dice | Mean logical Dice | Logical overlaps out of 137 | Healthy alarms out of 122 |
|---|---:|---:|---:|---:|
| Neural count | 35.063 / 30.987% | 13.069 / 11.857% | 26 / 24 | 1 / 1 |
| Fine type model | 66.905 / 59.892% | 28.186 / 28.465% | 48 / 52 | 4 / 12 |
| Pooled type model | 68.319 / 69.048% | 28.186 / 28.186% | 48 / 48 | 2 / 1 |
| Pooled shuffled control | 33.794 / 32.227% | 25.198 / 30.607% | 73 / 109 | 64 / 86 |

Pooling improved pooled Dice in both runs and reduced false alarms. It made no improvement in mean logical Dice over fine features. The shuffled control often marked broad regions on healthy photos too. The pooled type model missed 89 logical defects per run and achieved only 0.827 / 0.954% structural Dice. This is a partial inventory signal. It cannot replace the complete detector. The immediate limitation is coverage of other components, including long parts. Repeated evaluation on this benchmark cannot prove blind generalization.

## Reproduction

Use the [five dataset roots](SITE_SWAP_INVENTORY.md#reproduction). Run from the repository root in the vision environment.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python -m normal_parts.site_contrast_inventory "${roots[@]}"
python -m unittest tests.test_site_contrast_inventory tests.test_peak_set tests.test_site_mobile_material
```

The first column is the raw template detector. Each seed then contributes five columns in order of neural count, fine types, shuffled fine types, pooled types and shuffled pooled types. The four arrays give pooled Dice, mean Dice, overlap count and healthy alarms. Prototype discovery uses a fixed clustering seed of 42 for both network initializations.

# Finding a mobile inventory from learned material

A [stable layout](SITE_MASS_GEOMETRY.md) requires parts to keep returning to the same places. Bag contents can move freely. The earlier [center network](SITE_CENTER_FIELD.md) learned from gradient votes for circular shapes. Here we learn the appearance and scale of a compact part from normal photographs without using circle votes, supplied coordinates or a known count.

## From gaps to a learned detector

1. Fit the material network to the whole image. In each photograph keep the highest-weight colors accounting for 99% of its response. Close small gaps with a seven-pixel kernel. Discard the largest connected background region and examine up to ten of the largest remaining regions. These are candidate openings in the material. This assumption limits the method on solid parts.
2. Estimate typical area from the median largest opening. Collect square crops around openings between half and one and a half times this area. Their median grayscale appearance supplies a template. Its half-width is the rounded square root of that typical area. The template can follow noncircular shapes.
3. Rank ten candidate positions using normalized correlation and suppress nearby maxima. Choose the rank giving the greatest ratio of the fifth percentile at that rank to the 95th percentile at the next rank across all healthy training photographs. This search can represent one to nine expected parts.
4. Teach a small convolutional network to distinguish the top group from weaker matches, with random rotations, scaling and shifts. It sees image crops only. Reorder candidates by its scores and calibrate a cutoff from healthy validation photographs. Require at least two parts, the expected count on at least 95% of validation photographs and fewer than 95% of positions fixed within the learned tolerance.
5. Learn [set embeddings](SITE_CORRESPOND.md) on the accepted parts. If the count is right, compare each observed set to 64 healthy sets using different partners for different parts. Calibrate matching cost on healthy validation photographs with the expected number of detections. As a control, train a second encoder with parts shuffled between sets.

## Selection across five collections

Only bags qualified in both runs. Bottles and connectors proposed one part. Boxes proposed five or eight, with the expected count on 13 or 15 of 62 validation photographs. Trays proposed nine, with the expected count on 29 or 27 of 69. Bags proposed **four** with template widths 55 / 57 pixels. Their original template counts agreed on 54 / 52 of 60 validation photographs. The neural detector raised this to 59 / 59.

## Compact inventory on bags

Pairs give seeds 42 / 7. A shortage or incompatible set marks the learned support of healthy centers. A surplus marks the detected candidates. The raw comparison uses the same support and the original template scores. A logical hit requires overlap with the annotation. Structural alarms count nonempty masks on damaged images regardless of correctness. Mean Dice gives all 137 logical photos equal weight. Pooled Dice includes healthy false positives.

| Method | Healthy alarms / 122 | Structural alarms / 82 | Logical hits / 137 | Mean logical Dice | Pooled logical Dice |
|---|---:|---:|---:|---:|---:|
| Template count | 9 / 14 | 15 / 19 | 27 / 29 | 9.75 / 10.39% | 27.52 / 31.38% |
| Learned count | 0 / 0 | 7 / 7 | 25 / 26 | 10.89 / 11.42% | 32.93 / 35.75% |
| Learned count and shuffled sets | 0 / 0 | 9 / 9 | 40 / 50 | 19.50 / 26.20% | 56.74 / 72.21% |
| Learned count and intact sets | 0 / 0 | 11 / 9 | 52 / 51 | 26.26 / 26.84% | 69.95 / 73.38% |

Intact sets improved overlap at both seeds. The second seed's small margin over shuffled sets limits the evidence for the contribution of the set objective. The architecture still uses engineered shape extraction, ranking, thresholds, assignment and broad support masks. The full five-product detector remains unchanged.

## Reproduction

```bash
python -m normal_parts.site_mobile_material_check "$JUICE" "$BREAKFAST" "$BAGS" "$PINS" "$CONNECTORS"
python -m normal_parts.site_mobile_material_check "$BAGS" --spans
python -m unittest tests.test_site_mobile_material tests.test_site_center_field tests.test_site_correspond
```

## Why counting alone misses so many defects

A correct set of compact parts can accompany the wrong lengths of elongated parts. We fit the [paired length model](normal_parts/site_span_partner.py) after mobile inventory discovery. It finds recurring lengths in healthy images, trains a dense predictor from isolated examples and checks for weak evidence of a second part alongside low material mass. A missing part has no visible pixels. The envelope variant outlines the bounding rectangle of the learned support for inventory-wide violations. This remains an engineered localization assumption.

A fresh fit with `--spans` gave the following results on the same bag test set. The partner row uses a neural prediction of one expected length from the other in place of the dense length outline, with the missing-part check enabled.

| Method | Healthy alarms / 122 | Structural alarms / 82 | Logical hits / 137 | Mean logical Dice | Pooled logical Dice |
|---|---:|---:|---:|---:|---:|
| Compact parts and dense lengths | 9 / 10 | 29 / 27 | 128 / 129 | 55.92 / 57.41% | 70.98 / 74.32% |
| Also check for missing parts | 9 / 10 | 29 / 27 | 129 / 131 | 60.76 / 63.76% | 79.22 / 84.64% |
| Partner prediction | 13 / 9 | 30 / 27 | 122 / 124 | 58.23 / 60.98% | 79.09 / 84.55% |
| Missing check with envelope | 9 / 10 | 29 / 27 | 129 / 131 | 62.78 / 64.37% | 84.87 / 86.44% |

The length model explains most of the additional hits. The envelope improves pooled overlap without finding another defective photograph. The partner model loses hits in both runs. The gap between pooled and per-photo Dice remains large.

## Shared discovery and rotation check

`Inventory.learn(train, validation, seed)` fits one material response from healthy examples. It tests whether that response forms [stable sites](SITE_MASS_GEOMETRY.md) with reliable boundaries and no validation quantity alarms. If this fails, it reuses the same response to search for freely moving parts. A return value of `None` means neither hypothesis qualified. An abstention offers no prediction and must be counted separately when discussing coverage. The ordering and qualification tests are manually designed.

For a mobile inventory we keep whole-inventory alarms first and then local compact alarms. Otherwise we apply the length detector to the original photograph and three quarter-turns, rotating each mask back into the original coordinates. We compare three ways of using the same four predictions.

* Union accepts every predicted pixel.
* Pixel vote requires three views to mark the same pixel.
* Image vote (`turns`) requires at least three nonempty views and keeps the union of their outlines, including any pixels marked only by the fourth view.

The image vote can join unrelated alarms. Only the local length check is repeated at different angles. A rotation of the entire system could still change the prediction. Test errors informed these choices.

```bash
python -m normal_parts.site_mobile_material_check "$BAGS" --turns
python -m normal_parts.site_mobile_material_check "$JUICE" "$BREAKFAST" "$BAGS" "$PINS" "$CONNECTORS" --shared
```

### Bag rotation results

Fresh `--turns` runs reproduced the single-view controls above. These results also change precedence for local compact alarms relative to the single-view envelope. The last three rows share the same precedence.

| Method | Healthy alarms / 122 | Structural alarms / 82 | Logical hits / 137 | Mean logical Dice | Pooled logical Dice |
|---|---:|---:|---:|---:|---:|
| Single-view envelope | 9 / 10 | 29 / 27 | 129 / 131 | 62.78 / 64.37% | 84.87 / 86.44% |
| Union | 37 / 33 | 49 / 44 | 132 / 132 | 69.02 / 71.02% | 84.83 / 86.54% |
| Pixel vote | 7 / 5 | 20 / 23 | 124 / 127 | 55.28 / 57.94% | 84.62 / 86.29% |
| Image vote | 9 / 5 | 27 / 27 | 126 / 128 | 66.55 / 69.38% | 84.94 / 86.59% |

Image voting improved average Dice per logical photograph by 3.77 and 5.01 percentage points over a single view. It lost three logical hits in each run, with unchanged healthy alarms at seed 42 and five fewer at seed 7. Unconditional union recovered more cases but alarmed on over a quarter of good bags. The next question is whether weak proposals for an additional part can be verified using their visual appearance.

### Shared model coverage

At both seeds the shared model declined bottles, boxes and connectors. It selected a fixed layout on trays and overlapped 91 of 91 logical defects with no alarms on 138 good trays. Mean logical Dice was 85.48 / 86.29% and pooled logical Dice was 91.40 / 91.63%. There were 14 alarms on 81 structurally damaged trays in both runs. This is a logical inspection experiment. No structural localization claim follows from those alarms.

## Learning to verify an additional elongated part

Run `python -m normal_parts.site_mobile_material_check "$BAGS" --recount` for a separate experiment. In each healthy training photo the existing paired detector orders five candidates. The first two supply provisional positives and the rest supply negatives. These provisional labels can be wrong. A convolutional network inspects a grayscale crop along each candidate, sampled every second pixel from the existing alignment grid. It receives no category names, anomaly masks or test scores.

For each healthy validation photo we sort the five neural scores separately at each quarter-turn and take the median at each rank. An additional part must score above both the highest validation third-place score and the fifth percentile of validation second-place scores. The latter requires evidence comparable to a relatively weak genuine part.

For a new image the check preserves compact and whole-inventory alarms. Elsewhere, if the third candidate clears the limit, each view groups its three best candidates by nearest learned length and outlines the repeated type using the learned templates. We retain the union of the four outlines. Otherwise we retain the image vote. The assumption of a normal pair and the repeated-type rule remain hand-designed. The command reports this variant as `recount` alongside the existing controls.

### End-to-end inventory selection

A fresh `--shared` run fitted both seeds on all five healthy collections. Both runs selected the mobile inventory on bags. The template, count, intact matching, length, missing, partner, envelope, union, pixel vote and image vote rows all reproduced the separate runs to the three decimals printed by the audit. Together with the fixed layouts above, this covers two of five products. Declined products still require a different representation.

## Learning where a missing part could have been

The broad alarm covered a fixed rectangle, including pixels visibly occupied by existing parts. The largest errors on bags included two kinds of failure. Many correct inventory warnings had inaccurate outlines. Some incorrect inventory warnings covered nearly the entire bag for a localized length defect. This experiment addresses the first problem only.

The optional `--space` experiment learns two pixel maps from healthy photographs. The first estimates where parts can move. Its positive examples come from the convex hull of detected compact centers expanded by two estimated radii. Points farther than another four estimated radii outside this support supply negatives. Intermediate points receive no membership loss. The second map predicts currently occupied pixels. Its provisional labels come from disks around detected compact parts and aligned templates of elongated parts. Those shapes are still engineered. No hand-drawn bag boundary enters the network.

Three convolution layers with dilations 1, 2 and 4 read quarter-resolution color images without position channels. Two logits predict membership and occupancy. The audit reports membership alone as `area` and membership excluding occupied pixels as `free`. Only whole-inventory alarms are eligible. A wrong decision to issue a whole-inventory warning can still erase the actual local defect.

```bash
python -m normal_parts.site_mobile_material_check "$BAGS" --space
python -m unittest tests.test_site_free_space tests.test_site_span_count tests.test_site_mobile_material
```

### Fresh candidate verification results

The two `--recount` runs reproduced all previous rows through image voting. The third-place cutoffs were −0.08485 and 2.16121 on their respective networks. Logits are specific to each fit.

| Method | Healthy alarms / 122 | Structural alarms / 82 | Logical hits / 137 | Mean logical Dice | Pooled logical Dice |
|---|---:|---:|---:|---:|---:|
| Image vote | 9 / 5 | 27 / 27 | 126 / 128 | 66.55 / 69.38% | 84.94 / 86.59% |
| Also verify additional candidates | 10 / 5 | 28 / 28 | 132 / 133 | 70.61 / 72.67% | 85.18 / 86.83% |

The learned candidate check recovered six and five logical hits and improved mean logical Dice by 4.06 and 3.29 percentage points. It also added one alarm on a healthy bag in the first run. The two-seed result concerns this diagnostic detector only. The full five-product system has not changed.

## Missing or the wrong length?

A compact-set mismatch can highlight most of a bag even when the visible violation concerns only a short segment of one part. In a retrospective check, bags 089 and 100 each had about 2,200 annotated pixels, while the initial envelope covered 138,600. Conversely, when a part is absent, a weak second candidate can produce a spurious length measurement.

The `--presence` experiment learns a calibration function from healthy validation photos. For each rank we combine the median localization score over four views with the median aligned appearance score at that rank. The two rankings can refer to different parts. A small network learns that second place normally indicates presence and third place normally indicates background. We permit an absence warning only below both the minimum second-place output and the median third-place output on the calibration set.

* When a second part is unusually unlikely and no broad warning already exists, predict the available space.
* When a second part is likely and an inventory-wide warning already exists, require **all four views** to show a measurement outside both learned length ranges before replacing the broad warning with the union of length corrections.
* In other cases keep the previous prediction.

These rules use the learned evidence in a manually designed order. Concurrent count and length defects could be conflated. The validation photographs used to fit this function are not an independent evaluation set.

```bash
python -m normal_parts.site_mobile_material_check "$BAGS" --presence
python -m unittest tests.test_site_span_presence tests.test_site_free_space
```

### Available-space verification

Both fresh `--space` runs reproduced the candidate verification controls. Each row overlapped 132 / 133 of 137 logical defects. There were 10 / 5 alarms on 122 healthy bags and 28 / 28 alarms on 82 damaged bags.

| Prediction for a whole-inventory alarm | Mean logical Dice | Pooled logical Dice |
|---|---:|---:|
| Fixed envelope after candidate verification | 70.61 / 72.67% | 85.18 / 86.83% |
| Predicted area | 70.41 / 72.76% | 84.71 / 87.06% |
| Predicted area excluding occupied pixels | 71.01 / 73.28% | 86.28 / 88.46% |

Predicting the area alone gave inconsistent gains. Excluding occupied pixels improved pooled Dice over the predicted area by 1.57 and 1.40 percentage points. The benefit is mainly on large masks. This stage leaves the decisions to issue the alarms unchanged.

### Reusing rotated observations

We compared the inspection path from `2b8ab73` with `7e8eb75` on all 341 bag photos. Both paths received the same in-memory models, mixing seeds across components for this implementation check. All 4,774 boolean masks (14 variants per image) agreed pixel for pixel. Accumulated inference time was 156.35 seconds before and 65.86 seconds after reusing the four observations across checks on this machine. This timing excludes training. The mixed fit is excluded from the two-seed performance tables.

### Fresh presence checks

Two fresh `--presence` fits at `2b8ab73` reproduced the preceding available-space rows. The learned absence limits were −5.87489 and −6.10220.

| Method | Healthy alarms / 122 | Structural alarms / 82 | Logical hits / 137 | Mean logical Dice | Pooled logical Dice |
|---|---:|---:|---:|---:|---:|
| Available space | 10 / 5 | 28 / 28 | 132 / 133 | 71.01 / 73.28% | 86.28 / 88.46% |
| Also check presence | 10 / 5 | 28 / 28 | 132 / 133 | 72.52 / 74.39% | 88.88 / 90.22% |

The additional check improved pooled logical Dice by 2.605 and 1.759 percentage points at the precision reported by the audit. The aggregate hit and alarm counts were unchanged. Mean performance remains below 80% in both runs. These are isolated logical predictions. This comparison does not measure structural damage localization or replace the full hybrid detector.

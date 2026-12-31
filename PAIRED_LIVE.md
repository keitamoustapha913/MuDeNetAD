# Comparing learned inspection stages on the same photographs

Several long evaluations ended during the screw-bag fit or inspection. The [paired runner](paired_live.py) fits a base scene once per product and evaluates five masks on the same photo.

| Column | Contents |
|---|---|
| 0 | Base scene |
| 1 | Learned material displacement review |
| 2 | Learned material absence review |
| 3 | Both material reviews |
| 4 | Learned divider presence, both material reviews and attachment depth |

The grid can change the input to the material reviews. When the fitted grid changes, column 4 calls the complete learned inspector separately. Otherwise the two paths share the material result and the last column applies the same conditional attachment replacement as the inspector. Predictions are computed before reading the annotation. Each distinct prediction is encoded and decoded as a binary PNG in memory for counting. The changed list records exact differences from column 0 even when pixel totals match.

## Running and resuming

Use the five directories in the order in [the inventory setup](LIVE_INVENTORY.md). With no index argument the command measures all unfinished products. The optional indices are zero-based positions in the ordered list. Passing an empty list reads completed products without fitting. A partial result reports which collections remain. Run the last command after all product processes exit to obtain the aggregate report.

```bash
python -B -m paired_live .artifacts/five/live-both-7 7 "${roots[@]}" --indices 2 4
python -B -m paired_live .artifacts/five/live-both-7 7 "${roots[@]}" --indices 3 0 1
python -B -m paired_live .artifacts/five/live-both-7 7 "${roots[@]}" --indices
```

The runner verifies the input and code signature and checksums completed records. It saves training landmarks in NumPy format with pickling disabled, retaining unavailable confidence scores as negative infinity. Invalid coordinates, NaNs and positive infinity are rejected. Only training landmarks from other products enter transfer. The target gets a fresh fitted detector, and a cached target array must match the new array before reuse. No model weights or test maps are cached. This experiment uses its own checkpoints and leaves earlier runs intact.

## First completed comparison

At seed 7, all 310 baseline pushpin triples matched the prior replay. The three material-only columns preserved every baseline mask. The combined inspector changed 13 logical masks, improving 11 and reducing Dice on 063 and 067. Logical pooled Dice rose from 94.23% to 94.36%, and the mean across 91 logical photographs rose from 87.41% to 89.65%. Structural pooled Dice stayed at 85.36%. All 138 healthy trays stayed clear. The [changed-mask records](paired_live_pushpins_7.txt) show each key followed by baseline and combined triples in annotated, overlapping and predicted pixel order. Other products remain under evaluation.

## Connectors at seed 42

The integrated run reproduced all 312 [baseline triples](five_fresh_42.txt). Only the combined column changed, on the 12 missing-part photographs 035–046. All 12 triples matched the isolated [learned depth proposals](attachment_depth_results.txt). Ten outlines improved. Photos 038 and 046 regressed. Mean Dice on the 12 affected images rose from 82.45% to 91.57%.

| Connector metric | Base | Combined inspector |
|---|---:|---:|
| Logical pooled Dice | 95.57% | 95.83% |
| Logical mean per image | 86.87% | 87.89% |
| Structural pooled Dice | 89.38% | 89.38% |
| Combined pooled Dice | 95.24% | 95.48% |

All 119 healthy images remained clear. Four of 85 physical defects still had no overlap. The live comparison confirms the isolated gain on this collection and seed only. To reproduce it, pass the five roots in bottle, breakfast, bag, pushpin and connector order to `python -B -m paired_live .artifacts/five/live-both-42 42` and append `--indices 4`.

## Juice bottles at seed 7

All 330 baseline pixel triples matched the replay. None of the four experimental columns changed a bottle mask. Pooled Dice stayed at 87.83% logical, 86.84% structural and 87.70% combined. All 94 good bottles remained clear and three of 94 damaged bottles had zero overlap. To repeat the comparison, use seed 7 with the five ordered roots and `--indices 0`.

## Connectors at seed 7

The second live run reproduced all 312 baseline triples from the seed 7 replay. Only column 4 changed, on the same twelve logical photographs as seed 42. Every replacement triple matched the independent [attachment experiment](attachment_depth_results.txt). The [changed-mask records](paired_live_connectors_7.txt) list the photo key, three base counts and three updated counts in annotated, overlapping and predicted order.

| Connector metric | Base | Combined inspector |
|---|---:|---:|
| Logical pooled Dice | 95.66% | 95.94% |
| Logical mean per image | 87.36% | 88.52% |
| Structural pooled Dice | 89.25% | 89.25% |
| Combined pooled Dice | 95.32% | 95.58% |

Mean Dice on the 12 affected images rose from 81.28% to 91.68%. Both seeds improved ten outlines and reduced Dice on 038 and 046. All 119 healthy connectors remained clear and four physical defects still had zero overlap. Use seed 7 with the same five ordered roots and `--indices 4` to repeat. The two fits use the same test data, so consistency across initializations gives no independent test of generalization.

## Breakfast boxes at seed 7

The fresh run matched all 275 baseline pixel-count triples from the seed 7 replay. The absence review improved logical photographs 065 and 067. The displacement review improved 080, covering 15,902 of 17,754 annotated pixels compared with 1,806 previously. Combining both reviews preserved all three gains. Adding the divider and attachment checks made no further changes. The [three changed records](paired_live_box_7.txt) give the image key followed by baseline and combined counts in annotated, overlapping and predicted order.

| Breakfast box metric | Base | Combined inspector |
|---|---:|---:|
| Logical pooled Dice | 91.57% | 92.03% |
| Logical mean per image | 88.80% | 89.86% |
| Structural pooled Dice | 89.44% | 89.44% |
| Combined pooled Dice | 91.05% | 91.39% |

All 102 healthy photographs stayed clear. Seven physical defects still had zero overlap. Use seed 7 with the same five ordered roots and `--indices 1` to repeat.

## Full five-product comparison at seed 7

The final screw bag run matched all 341 baseline triples. None of the four experimental columns changed a screw bag mask. All 122 healthy bags stayed clear and five physical defects still had no overlap. With this run complete, all 1,568 fresh baseline triples agree with the retrospective seed 7 replay.

The [paired measurements](paired_fresh_7.txt) contain one row per photograph. The columns give the product, split and image key, annotated area, baseline overlap, baseline predicted area, combined inspector overlap and combined inspector predicted area. All areas are in pixels. The two inspectors saw the same images and shared the base fit. The runner compared their actual masks before storing counts.

| Localization | Base pooled Dice | Integrated pooled Dice | Base mean per image | Integrated mean per image |
|---|---:|---:|---:|---:|
| Logical | 92.52% | 92.68% | 87.66% | 88.40% |
| Structural | 88.60% | 88.60% | 74.79% | 74.79% |
| Combined | 92.13% | 92.28% | 82.06% | 82.48% |

All 15 pooled targets passed in both configurations. All 575 healthy products stayed clear, 561 of 561 logical cases had overlap and 413 of 432 damaged photographs had overlap. The integrated inspector changed 28 logical masks. It improved all three changed breakfast boxes, 11 of 13 pushpin trays and 10 of 12 connectors. The regressions were pushpins 063 and 067 and connectors 038 and 046. No physical masks changed.

The separate outline recovery experiments are excluded. This comparison checks reproducibility and paired changes on the development benchmark. Both training seeds use the same test photographs.

## Pushpins at seed 42

The fresh run matched all 310 seed 42 baseline triples. Only the integrated inspector changed masks, on the same 13 logical photographs as seed 7. Eleven improved and two regressed (063 and 067). Logical pooled Dice rose from 94.16% to 94.29%, mean logical Dice from 87.06% to 89.35% and combined pooled Dice from 94.02% to 94.15%. Structural Dice held at 85.16% and all 138 healthy trays stayed clear.

The [changed counts](paired_live_pushpins_42.txt) give baseline and integrated triples in annotated, overlapping and predicted order. Repeat with seed 42 and `--indices 3`. Both seeds evaluated the same photographs.

## Juice bottles at seed 42

The fresh run matched all 330 baseline triples. No experimental column changed any bottle mask at either seed. Pooled Dice at seed 42 remained 88.50% logical, 86.90% structural and 88.30% combined. All 94 healthy photos stayed clear. Three of the 94 damaged photos had zero overlap. Repeat with seed 42 and `--indices 0`.

## Screw bags at seed 42

The fresh run matched all 341 baseline triples. All four experimental columns preserved every bag mask at both seeds. At seed 42 the pooled scores were 92.85% logical, 85.19% structural and 92.70% combined. All 122 healthy bags stayed clear, all 137 logical defects had overlap and four of 82 damaged bags had zero overlap. Repeat with seed 42 and `--indices 2`.

## Verifying the paired exports

Use the original five root directories in bottle, breakfast, bag, tray and connector order. The exporter checks the input signature, checkpoint checksums, image order and correspondence between changed counts and changed masks. It writes the base and integrated pixel counts in the format described above.

```bash
python -B -m paired_export .artifacts/five/live-both-7 7 "${roots[@]}" | cmp - paired_fresh_7.txt
python -B -m paired_audit paired_fresh_7.txt five_fresh_42.txt
```

The seed 7 export matched the saved 1,568 rows byte for byte. The audit uses the seed 42 reference for image keys and annotated areas. The two base fits differ in 347 pixel-count triples across seeds. Within the seed 7 run the integrated variant improved 24 outlines and reduced Dice on four. The audit compares counts, so it cannot detect differences between masks with identical triples.

## Full five-product comparison at seed 42

The last 275 breakfast box photos completed the [second paired export](paired_fresh_42.txt). All 1,568 baseline triples matched the independent seed 42 baseline. Relative to their own baselines, the two runs improved the same 24 logical outlines and worsened the same four. Each retained all 15 pooled targets. Neither changed any physical outline.

| Localization | Base pooled Dice | Integrated pooled Dice | Base mean per image | Integrated mean per image |
|---|---:|---:|---:|---:|
| Logical | 92.62% | 92.78% | 87.50% | 88.22% |
| Structural | 88.58% | 88.58% | 74.92% | 74.92% |
| Combined | 92.22% | 92.36% | 82.03% | 82.44% |

All 575 healthy products stayed clear. The predictions overlapped every logical defect and 414 of 432 physical defects. Seed 7 had one additional physical miss on screw bags. Both fits use the same test data, so agreement shows consistency across initialization on this benchmark.

```bash
python -B -m paired_export .artifacts/five/live-both-42 42 "${roots[@]}" | cmp - paired_fresh_42.txt
python -B -m paired_audit paired_fresh_42.txt five_fresh_42.txt
```

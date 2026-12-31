# Rebuilding the five-product detector from photographs

The historical benchmark combines many experiments by reading saved counts. A count can tell us how much a prediction overlapped a defect. It cannot tell us where to draw the next prediction. The new image pipeline learns from healthy training and validation photographs and returns a boolean mask on a 640-pixel long edge. Only the audit reads saved predictions and annotations.

## What the inspector learns

1. A landmark detector searches for recurring parts. A network trained on layouts from the other collections predicts a single hidden landmark. Healthy validation photos calibrate how much to trust it. A separate network practices reconstructing multiple missing parts from partial layouts.
2. When there is no missing-part warning, the inspector checks whether a part agrees with its surroundings. On the bottle collection, it learned that a small region and its surroundings predict one another.
3. For moving objects, it learns typical counts and checks for surviving fragments before treating a shortage as a missing object. A different network learns which materials belong in recurring regions.
4. Two more checks look for a depleted material within a region and an unusually compact or empty arrangement across the photograph. The latter can mark the entire frame. Large masks strongly influence pooled Dice.
5. The repeated array checks look for a regular lattice in the mean healthy image. On these five collections only the pushpin tray qualified. The detector learns normal occupancy, aligns repeated shapes and uses synthetic breaks to predict missing material. It also checks thin extensions, unfamiliar colors, fragment boundaries and bent paths.

The [transferred scorer](SOURCE_ORDER.md) now uses the same training schedule when the collection paths are reordered. No product names or annotated coordinates enter the prediction rules. The rules for selecting and combining these models are still engineered. All five collections have contributed to development.

## Reproduction

From the repository root in the vision environment, use the following order.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
roots=(~/Downloads/juice_bottle .artifacts/cross/{breakfast_box,screw_bag} .artifacts/five/{pushpins,splicing_connectors})
for seed in 42 7
do
    python -m normal_parts.live_inventory_check "$seed" "${roots[@]}"
    python -m normal_parts.live_grid_check "$seed" "${roots[@]}"
done
```

The first command measures the inventory and whole-scene stages. The second runs the repeated array checks directly after those stages. The audit compares the number of annotated pixels, predicted pixels and correct pixels on every photograph, including empty outputs. Each predicted mask passes through a lossless PNG round trip. Matching counts do not guarantee identical contours.

To inspect a new photo from a collection, fit once and keep the returned models. The following example takes the five roots in the order above and an image from the fourth collection. The index selects the fitted model for the same camera and product.

```python
import sys
from pathlib import Path
import cv2 as cv
import torch
from normal_parts.data import read
from normal_parts.live_scene import fit_scenes

cv.setNumThreads(1)
torch.set_num_threads(1)
roots = list(map(Path, sys.argv[1:6]))
models = fit_scenes(roots, seed=42)
mask = models[3].predict(read(Path(sys.argv[6])))
```

## Fresh results from 1,568 photographs

The table shows pooled combined Dice and the number of defective photographs with any overlap. Each pair lists seeds 42 and 7. These are measurements from the newly connected subset of the experiments.

| Stage | Combined Dice | Defects touched out of 993 |
|---|---:|---:|
| Inventory and material coverage | 51.40% / 53.68% | 209 / 220 |
| Also check mixtures and whole scenes | 65.46% / 67.59% | 245 / 257 |
| Also check repeated arrays | 67.25% / 69.14% | 380 / 389 |

| Collection after these checks | Logical Dice | Structural Dice | Combined Dice |
|---|---:|---:|---:|
| Juice bottle | 44.44% / 44.52% | 0.10% / 0.00% | 39.79% / 40.30% |
| Breakfast box | 79.67% / 80.74% | 60.16% / 60.16% | 75.53% / 76.41% |
| Screw bag | 59.91% / 64.60% | 1.80% / 2.00% | 55.68% / 60.82% |
| Pushpins | 94.16% / 94.23% | 85.16% / 85.36% | 94.02% / 94.09% |
| Splicing connectors | 79.05% / 78.99% | 5.45% / 39.23% | 76.53% / 77.32% |
| **All** | **70.70% / 72.23%** | **36.39% / 40.30%** | **67.25% / 69.14%** |

The three stages matched the corresponding replay counts on every photograph. Run 42 left all 575 healthy images clear. Run 7 marked 4,952 pixels on healthy screw bag 012. Its detector accepted a fifth object with score 1.987 against a cutoff of 1.931. Requiring all extra objects to exceed the highest spare peak in the healthy calibration data would remove that alarm. The archived control also loses five overlapping logical warnings on screw bags in run 7. The live model retains the original rule pending stronger evidence.

## How much of the pushpin result is reproducible?

The initial layout model learned 15 positions. It touched only 37 / 40 of 172 defective trays. The repeated array checks reached all 91 logical and 81 structural cases in both runs. The 138 healthy trays stayed clear. Starting with an empty mask also reproduced every pushpin count in the final edge-agreement replay. Mean structural Dice per damaged photo was 80.65% / 80.89%, so some outlines still need work.

To check the repeated array model independently, run the following command for each seed. It tries every collection, evaluates eligible ones without a prior mask and compares them with both the isolated stages and the final replay.

```bash
python -m normal_parts.live_grid_check --grid-only 42 "${roots[@]}"
```

The other four collections still need additional stages. This run skips the intervening checks for moving objects, variants, connected parts and material damage, as well as the [later review](LIVE_REVIEW.md). The [historical five-product scores](FIVE_PRODUCT_PROGRESS.md) remain retrospective. Testing on the same images used during development cannot establish performance on unseen products.

## Rechecking moving objects

The mobile review in `fit_scenes` checks the texture of elongated parts and compares recentered compact parts with their nearest healthy examples. It learns the extent of the enclosure from normal photographs. If a partial object survives where an item appeared missing, the model can replace a broad warning with the local difference. Use `recheck=False, composition=False` for the preceding table and `composition=False` for the mobile recheck alone.

Only screw bags qualified. The following values use masks from direct photo inference in both runs. The other four collections keep their predictions above.

| Metric | Seed 42 | Seed 7 |
|---|---:|---:|
| Screw bag logical Dice | 88.43% | 86.42% |
| Screw bag structural Dice | 3.38% | 2.06% |
| Screw bag combined Dice | 86.52% | 83.73% |
| Logical photos touched | 59/137 | 60/137 |
| Structural photos touched | 14/82 | 11/82 |
| Mean combined Dice per defective bag | 26.63% | 25.26% |
| All five pooled logical Dice | 80.17% | 79.59% |
| All five pooled structural Dice | 41.49% | 42.74% |
| All five pooled combined Dice | 77.04% | 76.50% |
| All five mean combined Dice per defective photo | 33.18% | 33.54% |

The broad enclosure predictions explain how pooled scores can improve while individual damage remains difficult. One fewer damaged bag had any overlap in each run, and the false alarm on healthy bag 012 persisted in run 7. Earlier classification of that bag produced five peaks. This recheck operates on three or four peaks, so it leaves that decision alone.

To reproduce the new comparison, run the following command for each seed.

```bash
python -m normal_parts.live_grid_check --recheck 42 "${roots[@]}"
```

## Learning variants, linked parts and damage

The default model now includes the composition checks below. Healthy images determine which checks qualify. Color clusters and recurring texture positions identified the bottle variants. Repeated pairs supported attachment prediction and a grayscale segmentation network on connectors. Texture changes across adjacent regions and counts of recurring appearances helped on breakfast boxes. Angular damage, abnormal sizes and enclosure tears improved screw bag localization.

The new checks used the fitted upstream models from the preceding experiments. Both seeds produced fresh masks, with every photograph matching the historical pixel counts through the print detail stage. These measurements do not establish blind generalization. The selectors, thresholds and rules for replacing earlier warnings still include manual choices.

| Product | Logical Dice 42 / 7 | Structural Dice 42 / 7 | Combined Dice 42 / 7 | Structural photos touched 42 / 7 |
|---|---:|---:|---:|---:|
| Juice bottle | 88.50% / 87.83% | 81.94% / 81.94% | 87.64% / 87.07% | 66 / 66 of 94 |
| Breakfast box | 87.71% / 87.75% | 85.62% / 85.62% | 87.21% / 87.25% | 19 / 19 of 90 |
| Screw bag | 88.43% / 86.42% | 54.89% / 55.69% | 87.87% / 85.94% | 38 / 33 of 82 |
| Pushpins | 94.16% / 94.23% | 85.16% / 85.36% | 94.02% / 94.09% | 81 / 81 of 81 |
| Splicing connectors | 94.28% / 94.26% | 86.23% / 86.07% | 93.87% / 93.85% | 36 / 36 of 85 |
| **All** | **90.06% / 89.29%** | **83.22% / 83.28%** | **89.41% / 88.73%** | **240 / 235 of 432** |

Compared with mobile review alone, the system touched 301 / 292 additional defective photographs in total. Mean combined Dice per defective photo rose to 59.57% / 59.22%. The single healthy alarm on screw bag 012 persisted in run 7. Mean structural Dice on breakfast boxes remained at 18.70% despite a pooled 85.62%. Large damaged regions contribute far more pixels than small chips.

Run the full comparison through this stage with the same roots and environment as above.

```bash
for seed in 42 7
do
    python -m normal_parts.live_composition_check --without-compact --without-learned-cores --without-cores --without-gaps --without-calibrated-exchange --without-origin --without-interiors --without-breaks --without-surplus --without-overlays --without-exchanges --without-pose-counts --without-material-outlines --without-edge-detail --without-shading --without-landmarks --without-learned-path --without-review --without-relationships --without-context --without-outlines --without-radial --without-texture --without-lengths --without-surfaces "$seed" "${roots[@]}"
done
```

## Predicting missing lengths

Only the screw bags showed two reliable length groups. Their typical lengths were 113.55 and 165.29 pixels on the working grid. The model learns to predict one length from the other visible objects, reconstruct missing counts after hiding parts and check the alignment and continuity of candidate shapes. It can extend a partial warning when a learned alignment score exceeds its healthy cutoff and the new area is more than 1.5 times the previous area.

We applied the four length checks directly after the composition stage above. This order skips other intervening experiments in the historical sequence. Both runs matched the count audit for this selection. The new checks used the live models already fitted on healthy photos. Fresh fitting also matched the selected counts for both seeds across all 1,568 photographs.

| Screw bag measurement | Before 42 / 7 | With length checks 42 / 7 |
|---|---:|---:|
| Logical photos touched out of 137 | 59 / 60 | 121 / 120 |
| Damaged photos touched out of 82 | 38 / 33 | 43 / 38 |
| Mean logical Dice per photo | 37.10% / 36.55% | 69.73% / 67.97% |
| Pooled logical Dice | 88.43% / 86.42% | 89.06% / 87.04% |
| Pooled structural Dice | 54.89% / 55.69% | 56.54% / 57.35% |
| Pooled combined Dice | 87.87% / 85.94% | 88.49% / 86.56% |

No earlier overlapping prediction became a complete miss. The other four products were unchanged. Across all five products the results were as follows.

| Measurement | Seed 42 | Seed 7 |
|---|---:|---:|
| Pooled logical Dice | 90.27% | 89.49% |
| Pooled structural Dice | 83.25% | 83.31% |
| Pooled combined Dice | 89.60% | 88.91% |
| Mean combined Dice per defective photo | 64.34% | 63.82% |
| Logical photos touched | 517/561 | 516/561 |
| Structural photos touched | 245/432 | 240/432 |
| Healthy alarms | 0/575 | 1/575 |

Use the same environment and collection order as above. The default `fit_scenes` includes the length checks. Use `lengths=False` for the preceding comparison.

```bash
for seed in 42 7
do
    python -m normal_parts.live_composition_check --without-compact --without-learned-cores --without-cores --without-gaps --without-calibrated-exchange --without-origin --without-interiors --without-breaks --without-surplus --without-overlays --without-exchanges --without-pose-counts --without-material-outlines --without-edge-detail --without-shading --without-landmarks --without-learned-path --without-review --without-relationships --without-context --without-outlines --without-radial --without-texture --without-surfaces "$seed" "${roots[@]}"
done
```

## Separating exposed material from labels and loose parts

A change in the liquid can leave both labels intact. On collections with stable appearance groups the model estimates which pixels vary across groups and removes the two matched label areas from a widespread color warning. On collections with a moving inventory it learns the appearance of occupied areas, then inspects what remains unexplained. A separate network practices distinguishing healthy colors from synthetic tints on every collection. It can add an outline when the earlier checks found nothing. Healthy validation photos set the limits for unusual color and residual area.

We fitted these checks on healthy photographs and ran them on masks from the previously fitted detector after print detail and before the four length checks. Predicted areas and overlap counts matched the selected replay for all 1,568 photographs in both runs. Two subsequent clean fits also reproduced these counts. The following comparison uses the same test photographs as the previous experiments. Each pair reports seeds 42 and 7.

| Product | Logical Dice (%) | Structural Dice (%) | Combined Dice (%) | Damaged photos with overlap |
|---|---:|---:|---:|---:|
| Juice bottle | 88.50 / 87.83 | 85.56 / 85.56 | 88.13 / 87.54 | 68 / 68 of 94 |
| Breakfast box | 87.71 / 87.75 | 86.06 / 86.07 | 87.32 / 87.35 | 24 / 24 of 90 |
| Screw bag | 89.18 / 87.17 | 63.76 / 65.99 | 88.72 / 86.82 | 54 / 51 of 82 |
| Pushpins | 94.16 / 94.23 | 85.16 / 85.36 | 94.02 / 94.09 | 81 / 81 of 81 |
| Splicing connectors | 94.28 / 94.26 | 86.92 / 86.75 | 93.90 / 93.88 | 39 / 40 of 85 |
| All five | 90.31 / 89.53 | 84.73 / 84.85 | 89.78 / 89.10 | 266 / 264 of 432 |

Both runs passed 14 of 15 pooled thresholds. The remaining gap was physical damage in screw bags. Mean combined Dice per defective photo rose to 66.45% / 66.10%. Logical overlap reached 524 / 523 of 561 photos. Healthy warnings stayed at zero / one of 575. The high pooled breakfast score still hides 66 complete physical misses in each run.

The residue proposal on logical bag 060 displaced a length prediction that had covered only 14 of 7,368 annotated pixels. Running length checks first and protecting all existing masks in a count replay retained that slight overlap but reduced bag structural Dice to 59.86% / 62.10%. We kept the stronger structural result. The order and decision rules were selected retrospectively.

Run the comparison from healthy photographs with the environment and roots above. Use `surfaces=False` in `fit_scenes` to omit the three checks.

```bash
for seed in 42 7
do
    python -m normal_parts.live_composition_check --without-compact --without-learned-cores --without-cores --without-gaps --without-calibrated-exchange --without-origin --without-interiors --without-breaks --without-surplus --without-overlays --without-exchanges --without-pose-counts --without-material-outlines --without-edge-detail --without-shading --without-landmarks --without-learned-path --without-review --without-relationships --without-context --without-outlines --without-radial --without-texture "$seed" "${roots[@]}"
done
```

## Checking the surface and ends of elongated parts

An inventory can contain the right number of objects while one has a smooth shaft or a missing end. The inspector looks for thin lines that are stronger than any healthy example, compares repeating texture against healthy patches and learns which end looks incomplete. A fourth check looks again for unexplained material after accounting for bright parts. It can replace an existing warning only within a limited area range and when an extra landmark does not explain the warning.

These checks share the moving inventory geometry with a narrower margin. Only the screw bags qualified. We fitted these checks on healthy photographs and applied them to the previous live masks after the three surface checks and before length recovery. Both seeds matched the selected replay counts on all 1,568 photographs. No previous overlap was lost entirely. Values below are paired by training seed, 42 then 7.

| Screw bags | Before | With texture checks |
|---|---:|---:|
| Structural Dice (%) | 63.76 / 65.99 | 73.36 / 73.66 |
| Mean structural Dice per damaged photo (%) | 48.04 / 46.83 | 57.83 / 54.76 |
| Damaged photos with overlap out of 82 | 54 / 51 | 65 / 59 |
| Logical Dice (%) | 89.18 / 87.17 | 89.18 / 87.18 |
| Combined Dice (%) | 88.72 / 86.82 | 88.87 / 86.95 |

Across all five products, pooled structural Dice reached 85.25% / 85.26%. Screw bags still fell short of the individual 85% goal. Overall pooled Dice reached 89.82% / 89.14%, while mean Dice per defective photo was 67.25% / 66.78%. The same healthy alarm remained in seed 7. These checks use engineered eligibility and replacement rules. They have been evaluated on the familiar development benchmark.

To reproduce the comparison use the same environment and collection order. Pass `texture=False` to `fit_scenes` to omit these checks.

```bash
for seed in 42 7
do
    python -m normal_parts.live_composition_check --without-compact --without-learned-cores --without-cores --without-gaps --without-calibrated-exchange --without-origin --without-interiors --without-breaks --without-surplus --without-overlays --without-exchanges --without-pose-counts --without-material-outlines --without-edge-detail --without-shading --without-landmarks --without-learned-path --without-review --without-relationships --without-context --without-outlines --without-radial "$seed" "${roots[@]}"
done
```

## Checking the center and rim of moving parts

A circular part with a damaged edge can look like an extra object. A broad inventory warning can then cover far more than the damage. We sampled brightness along rays from each candidate center. Networks trained on healthy examples learn to recognize a component, distinguish two types and predict missing arcs. The count review runs only when the two types are evenly represented in at least 95% of validation photos. A normal count can clear an earlier surplus warning only when the predicted pixels still match the original component mask.

The inspector also checks aligned elongated parts for unusual colors, coatings and faint texture. The rules for combining these predictions and the assumption of two balanced groups are engineered. Only screw bags qualified on this benchmark. Both seeds matched the selected counts on all 1,568 photographs using previously fitted masks and a fresh compact inventory. No existing overlap was lost entirely.

| Screw bag measurement | Before 42 / 7 | After 42 / 7 |
|---|---:|---:|
| Logical Dice (%) | 89.18 / 87.18 | 90.25 / 88.29 |
| Structural Dice (%) | 73.36 / 73.66 | 80.17 / 80.18 |
| Combined Dice (%) | 88.87 / 86.95 | 90.06 / 88.13 |
| Mean structural Dice per damaged photo (%) | 57.83 / 54.76 | 70.46 / 70.16 |
| Damaged photos with overlap out of 82 | 65 / 59 | 75 / 73 |
| Healthy alarms out of 122 | 0 / 1 | 0 / 0 |

Use the same environment and collection order. Set `radial=False` in `fit_scenes` to omit the checks.

```bash
for seed in 42 7
do
    python -m normal_parts.live_composition_check --without-compact --without-learned-cores --without-cores --without-gaps --without-calibrated-exchange --without-origin --without-interiors --without-breaks --without-surplus --without-overlays --without-exchanges --without-pose-counts --without-material-outlines --without-edge-detail --without-shading --without-landmarks --without-learned-path --without-review --without-relationships --without-context --without-outlines "$seed" "${roots[@]}"
done
```

## Measuring the detector without archived predictions

Run this from the repository root with the five roots in the order listed above.

```bash
for seed in 42 7
do
    python -m normal_parts.live_evaluate "$seed" "${roots[@]}"
done
```

This command fits the current detector on healthy training and validation photographs and scores its binary predictions against test annotations. It does not read saved experiments. The JSON report gives the number of passed targets, the pixel counts behind each score and the number of damaged photographs with any overlap. Precision, recall, IoU, pooled Dice and mean Dice are percentages. Each product has three strict pooled thresholds. The aggregate across products is informational.

Healthy false alarms add predicted pixels to each relevant pool. Each healthy photo enters the combined pool once. Mean Dice gives each defective photo equal weight. A single correctly highlighted pixel counts toward overlap, so that count alone cannot show whether a defect was outlined well.

## Refining incomplete outlines

The previous inspector could highlight just the core of an unfamiliar object or outline a much larger area around a damaged opening. We train a network to recover missing parts of healthy foreground shapes from deliberately incomplete masks. We also compare the ends of elongated objects with normal examples and learn contours around openings. A cross-section check adjusts the width of thin reflective shapes. All collections get a check for interruptions in normally consistent color patterns.

The inspector chooses these checks from healthy image statistics. Several decisions still use hand-selected rules, including how close the old and new mask areas must be and how much evidence a reflection needs. We calibrated these decisions retrospectively on the same benchmark. The scores do not establish performance on unseen products.

To run the additional comparison against saved experiments use the following loop. Set `outlines=False` in `fit_scenes` to omit the refinements.

```bash
for seed in 42 7
do
    python -m normal_parts.live_composition_check --without-compact --without-learned-cores --without-cores --without-gaps --without-calibrated-exchange --without-origin --without-interiors --without-breaks --without-surplus --without-overlays --without-exchanges --without-pose-counts --without-material-outlines --without-edge-detail --without-shading --without-landmarks --without-learned-path --without-review --without-relationships --without-context "$seed" "${roots[@]}"
done
```

### Five-product comparison with outline refinements

The direct score report counted 15 of 15 pooled thresholds above target for each seed. We fitted the new models on healthy photos, used the live masks from previously fitted stages, then ran the length checks. A separate comparison matched the predicted area and correct overlap for every one of the 1,568 photographs in both runs. These are incremental measurements. Fresh end-to-end fits are a separate verification step.

| Product | Logical Dice (%) | Structural Dice (%) | Combined Dice (%) | Physical overlap |
|---|---:|---:|---:|---:|
| Juice bottle | 88.50 / 87.83 | 85.56 / 85.56 | 88.13 / 87.54 | 68 / 68 of 94 |
| Breakfast box | 87.71 / 87.75 | 86.06 / 86.07 | 87.32 / 87.35 | 24 / 24 of 90 |
| Screw bag | 90.23 / 88.25 | 85.19 / 85.52 | 90.13 / 88.20 | 78 / 77 of 82 |
| Pushpins | 94.16 / 94.23 | 85.16 / 85.36 | 94.02 / 94.09 | 81 / 81 of 81 |
| Splicing connectors | 94.29 / 94.27 | 86.94 / 86.76 | 93.91 / 93.88 | 40 / 41 of 85 |
| All five | 90.67 / 89.90 | 85.99 / 85.99 | 90.22 / 89.52 | 291 / 291 of 432 |

Screw-bag structural Dice rose by 5.02 / 5.34 percentage points. Mean Dice per damaged bag rose to 75.80% / 76.27%. Logical Dice on bags fell slightly in both runs. No previously overlapping case was completely lost. Both runs left all 575 healthy photographs clear.

The weakest margins were 0.16 points on pushpins and 0.19 points on screw bags. Across all products, 526 / 525 of 561 logical cases had any correct overlap. Mean combined Dice per defective photo was 69.20% / 68.98%. Both runs missed 141 damaged photos entirely. Breakfast boxes accounted for 66 of those misses and connectors accounted for 45 / 44. These two groups warrant the next investigation.

## Learning color, texture and relationships from healthy photographs

A color can look ordinary across a whole product and still be unusual at a particular location. We remember the color and location of healthy patches. A neural network also predicts how rough the surface should look given the local color and position. Finally, two independently initialized networks at each of two distances learn to recognize a changed center color from its surroundings. They practice on synthetic color changes. Both networks must exceed 1.5 times their respective healthy validation maxima at the same distance. The context checks run only on previously empty predictions.

The relationship checks tackle two different problems.

- When paired rows recur, the model learns which attachment positions were paired in healthy examples. It estimates the range of normal paths between them. A confident mismatch can revise an existing outline.
- A texture classifier learns from recurring regions. We check how much of a learned region is vacant and where the boundary between two materials falls. These checks require an empty prediction.

The pipeline runs these checks after length recovery on the same 640-pixel grid. It skips the historical native-resolution detail experiment. The order and confidence rules are engineering decisions. The network that predicts local color uses training seed 13 to confirm seed 42 and seed 91 to confirm seed 7.

To compare the two stages use the same collection order and environment. The first command includes context only and the second includes both additions. Set `context=False` or `relationships=False` in `fit_scenes` to omit the corresponding checks.

```bash
for seed in 42 7
do
    python -m normal_parts.live_composition_check --without-compact --without-learned-cores --without-cores --without-gaps --without-calibrated-exchange --without-origin --without-interiors --without-breaks --without-surplus --without-overlays --without-exchanges --without-pose-counts --without-material-outlines --without-edge-detail --without-shading --without-landmarks --without-learned-path --without-review --without-relationships "$seed" "${roots[@]}"
    python -m normal_parts.live_composition_check --without-compact --without-learned-cores --without-cores --without-gaps --without-calibrated-exchange --without-origin --without-interiors --without-breaks --without-surplus --without-overlays --without-exchanges --without-pose-counts --without-material-outlines --without-edge-detail --without-shading --without-landmarks --without-learned-path --without-review "$seed" "${roots[@]}"
done
```

### Contribution of local context

The context stage added 23 / 24 nonempty predictions. Every one touched an annotated defect. All earlier nonempty counts stayed unchanged. The two training seeds are 42 / 7 throughout. The first two intermediate rows use the saved count controls. We fitted the full context stage on healthy photos, ran it on the photographs with empty live predictions and checked all 1,568 counts per seed against the selected replay.

| Stage | Logical overlap out of 561 | Physical overlap out of 432 | Mean combined Dice per defective photo (%) |
|---|---:|---:|---:|
| Previous outlines | 526 / 525 | 291 / 291 | 69.20 / 68.98 |
| Add color and position | 527 / 526 | 306 / 306 | 70.23 / 70.01 |
| Add learned roughness | 527 / 526 | 308 / 307 | 70.29 / 70.07 |
| Add verified neighborhood conflicts | 531 / 530 | 309 / 310 | 70.50 / 70.40 |

Both runs recovered 14 breakfast boxes and two bottles. The remaining seven / eight new predictions were on connectors. The average Dice of the new connector warnings was only 43.35% / 45.62%. An overlap can still be a poor outline.

### Contribution of learned relationships

Nine breakfast boxes and one connector gained logical overlap in each run. Each of these ten new outlines exceeded 83% Dice. Of the 23 / 24 existing connector predictions that changed, 20 / 21 improved. Three became less accurate in each run. The largest declines were 1.83 / 2.09 percentage points. No previously overlapping case was lost entirely.

| Product | Logical Dice (%) | Structural Dice (%) | Combined Dice (%) | Logical overlap | Physical overlap |
|---|---:|---:|---:|---:|---:|
| Juice bottle | 88.50 / 87.83 | 85.78 / 85.78 | 88.15 / 87.57 | 142 / 142 of 142 | 70 / 70 of 94 |
| Breakfast box | 89.49 / 89.52 | 86.73 / 86.75 | 88.84 / 88.87 | 79 / 79 of 83 | 37 / 37 of 90 |
| Screw bag | 90.23 / 88.25 | 85.19 / 85.52 | 90.13 / 88.20 | 129 / 128 of 137 | 78 / 77 of 82 |
| Pushpins | 94.16 / 94.23 | 85.16 / 85.36 | 94.02 / 94.09 | 91 / 91 of 91 | 81 / 81 of 81 |
| Splicing connectors | 95.54 / 95.62 | 87.36 / 87.21 | 95.11 / 95.19 | 100 / 100 of 108 | 43 / 45 of 85 |
| All five | 91.29 / 90.54 | 86.48 / 86.50 | 90.83 / 90.16 | 541 / 540 of 561 | 309 / 310 of 432 |

Both incremental runs matched the selected replay counts across all 1,568 photographs. The direct evaluator passed all 15 pooled thresholds with zero alarms on 575 healthy products. Mean logical Dice per defective photo was 82.21% / 81.67%. Mean structural Dice was 57.82% / 58.35%. Mean combined Dice was 71.60% / 71.52%.

The largest gap remains small physical defects. All 53 missed breakfast boxes and 42 / 40 missed connectors had empty predictions. This makes them candidates for further checks that leave existing outlines alone. These results use earlier fitted stages on a familiar benchmark. Fresh fits and blind evaluation answer separate questions about reproducibility and generalization.

## A second look at photographs with empty predictions

Large defects dominated pooled Dice. The previous detector missed 53 damaged breakfast boxes and 42 / 40 damaged connectors entirely. It returned an empty mask in every one of those cases. We added three checks that leave every existing nonempty prediction intact.

1. Review the compatibility and position of parts, dents, peeling, edges and material paths. This raised physical overlap from 309 / 310 to 342 / 344 of 432 and logical overlap from 541 / 540 to 543 / 544 of 561.
2. Learn to follow a thin path using color examples from healthy photographs. In the archived comparison a hand-designed tracing method touched 74 / 72 damaged connectors. The learned path touched 76 / 76 and achieved higher mean structural Dice at 68.91% / 68.59% versus 68.05% / 67.21%. Combining both methods gave slightly higher pooled structural Dice at 88.93% / 88.74% with the same coverage. We kept the learned method alone to avoid the extra tracing rules.
3. Align a recurring high-contrast feature before inspecting fine detail. Require agreement between a statistical comparison and a network trained on synthetic changes. This recovered eight additional damaged bottles in each run.

The table reports seeds 42 / 7. We combined measurements from separately fitted checks on real photographs with earlier counts, using only the first nonempty prediction. We verified all 1,568 resulting pixel-count triples per seed against the selected replay. This incremental check does not establish a fresh end-to-end retraining result. The earlier stage through radial checks also passed a fresh fit and count comparison for both seeds.

| Product | Logical Dice (%) | Structural Dice (%) | Combined Dice (%) | Logical overlap | Physical overlap |
|---|---:|---:|---:|---:|---:|
| Juice bottle | 88.50 / 87.83 | 86.90 / 86.84 | 88.30 / 87.70 | 142 / 142 of 142 | 91 / 91 of 94 |
| Breakfast box | 89.49 / 89.52 | 86.95 / 86.99 | 88.89 / 88.92 | 79 / 79 of 83 | 48 / 49 of 90 |
| Screw bag | 90.23 / 88.27 | 85.19 / 85.52 | 90.13 / 88.22 | 129 / 129 of 137 | 78 / 77 of 82 |
| Pushpins | 94.16 / 94.23 | 85.16 / 85.36 | 94.02 / 94.09 | 91 / 91 of 91 | 81 / 81 of 81 |
| Splicing connectors | 95.56 / 95.65 | 88.86 / 88.70 | 95.20 / 95.28 | 108 / 108 of 108 | 76 / 76 of 85 |
| All five | 91.30 / 90.56 | 87.01 / 87.03 | 90.88 / 90.22 | 549 / 549 of 561 | 374 / 374 of 432 |

Both runs passed all 15 pooled thresholds and left all 575 healthy photos clear. Any overlap counts even one correct pixel. Giving each defective photograph equal weight, mean combined Dice rose from 71.60% / 71.52% to 76.73% / 76.63%. Mean structural Dice reached 68.22% / 68.39%. Breakfast boxes still account for 42 / 41 of the 58 physical misses and average only 39.32% / 40.11% structural Dice.

Use the same roots and environment as above to audit the full pipeline. For review alone add `--without-learned-path --without-landmarks`. Omit just `--without-landmarks` to include the path stage. These stages share some fixed ensemble members across seeds. All measurements are retrospective. The choice of checks and their order still depend on human engineering.

```bash
for seed in 42 7
do
    python -m normal_parts.live_composition_check --without-compact --without-learned-cores --without-cores --without-gaps --without-calibrated-exchange --without-origin --without-interiors --without-breaks --without-surplus --without-overlays --without-exchanges --without-pose-counts --without-material-outlines --without-edge-detail --without-shading "$seed" "${roots[@]}"
done
```

## Learning to recognize damage on recurring materials

The detector returned no pixels for 42 / 41 of 90 damaged boxes. Their median annotated areas were 1,360.5 / 1,420 pixels versus 5,009.5 / 4,439 for cases with overlap. They accounted for only 7.85% / 7.78% of annotated structural pixels. The direct evaluator now distinguishes empty masks from nonempty masks that missed the defect entirely. Its area statistics count annotated pixels on the evaluation grid using one area per photo.

We grouped missed photos by which automatically discovered material contained a majority of the defective pixels. Thirty misses in each run fell in the region the synthetic training exercise selected. Another 10 / 9 fell in the other region. Neither region had a majority in the remaining two photos per seed. The test masks were used for this diagnosis only.

The new check selects a recurring region by comparing how reliably a classifier recognizes artificial edits in held-out healthy patches. Training on synthetic dents adds realistic changes in shading along an edge. Two networks learn independently. The detector averages their responses, adds local texture and compares the strongest responses at three scales with healthy validation peaks. A model trained with ordinary synthetic changes supplies a fallback when this gives no outline. Existing predictions always take priority.

The selection exercise uses seed 42. The shading models use seeds 42 and 13 or 7 and 91. The scoring rules and order are still engineered. To disable this check use `shading=False` in `fit_scenes`. The first command audits this stage against archived counts. The second runs the current full pipeline without archived predictions.

```bash
for seed in 42 7
do
    python -m normal_parts.live_composition_check --without-compact --without-learned-cores --without-cores --without-gaps --without-calibrated-exchange --without-origin --without-interiors --without-breaks --without-surplus --without-overlays --without-exchanges --without-pose-counts --without-material-outlines --without-edge-detail "$seed" "${roots[@]}"
    python -m normal_parts.live_evaluate "$seed" "${roots[@]}"
done
```

### Incremental comparison

Both shading models trained from healthy box photographs matched the archived count triples on all 275 box photographs before fusion. Applying these predictions only to empty masks matched the selected replay over 1,568 photographs for both seeds. The benchmark informed development.

| Measurement | Seed 42 | Seed 7 |
|---|---:|---:|
| Box logical overlap | 83 of 83 | 83 of 83 |
| Box structural overlap | 54 of 90 | 55 of 90 |
| Box pooled logical Dice (%) | 89.60 | 89.69 |
| Box pooled structural Dice (%) | 87.25 | 87.30 |
| Box mean structural Dice (%) | 44.13 | 44.97 |
| All products with any overlap | 933 of 993 | 933 of 993 |
| Mean combined Dice per photo (%) | 77.36 | 77.33 |
| Healthy alarms | 0 of 575 | 0 of 575 |

Both comparisons added four logical and six physical cases and passed all 15 pooled thresholds. The remaining 36 / 35 missed damaged boxes include 24 in the selected material. Extending inspection to the other region alone cannot resolve most of those misses.

## Learning to recognize unusual edges

Many damaged boxes still produced empty masks after the shading check. A scratch can have a bright edge beside a dark one. Averaging the directions of the two edges can cancel the signal. Their common orientation still carries information.

We trained a network to estimate how much a pixel normally changes between two photographs from changes around it in a different pair. We hid the center pixel. We kept regions that repeated across two pairs of initializations and selected a material using synthetic edits on healthy photographs. Both edge classifiers share that learned region.

The classifiers practice on synthetic splits and dents. They see the strength and orientation of edges at four scales. One measures a broad neighborhood. The other includes fine color differences. We accept the broad outline when its peak exceeds the healthy validation maximum by more than 5%. Otherwise we use the local outline if it exceeds its own healthy maximum. These thresholds and the choice of which outline takes precedence are engineered. Both stages preserve previous nonempty predictions.

### Which evidence helped?

The table uses saved counts for the comparisons. Each entry shows seed 42 / 7. Mean Dice gives every damaged box equal weight.

| Additional check | Damaged boxes with overlap out of 90 | Mean structural Dice (%) | Pooled structural Dice (%) | Healthy box alarms out of 102 |
|---|---:|---:|---:|---:|
| None after shading | 54 / 55 | 44.13 / 44.97 | 87.25 / 87.30 | 0 / 0 |
| Broad edges alone without margin | 57 / 59 | 45.94 / 47.03 | 87.26 / 87.27 | 0 / 1 |
| Local color and edges alone | 57 / 60 | 46.44 / 47.59 | 87.30 / 87.36 | 0 / 0 |
| Broad with margin and local fallback | 58 / 62 | 46.65 / 48.07 | 87.27 / 87.35 | 0 / 0 |

Combining the two signals recovered more individual defects than either alone. The local model alone gave slightly higher pooled Dice. The remaining 32 / 28 misses include two large defects of 14,560 and 13,863 pixels each. The method still needs work on both small details and larger missing areas.

A separate control trained the shading detector on the other discovered material. On seed 42 it added two correct overlaps after edge inspection. One prediction covered 8,956 pixels for a 1,032-pixel annotation. Mean structural Dice rose to 47.56% while pooled structural Dice fell to 87.12%. This control is excluded from the default pipeline.

The earlier stage through outline refinement passed fresh training and count verification for both seeds across all five collections. To reproduce the current pipeline use the original root order and environment. Set `edge_detail=False` in `fit_scenes` to skip this step.

```bash
for seed in 42 7
do
    python -m normal_parts.live_composition_check --without-compact --without-learned-cores --without-cores --without-gaps --without-calibrated-exchange --without-origin --without-interiors --without-breaks --without-surplus --without-overlays --without-exchanges --without-pose-counts --without-material-outlines "$seed" "${roots[@]}"
    python -m normal_parts.live_evaluate "$seed" "${roots[@]}"
done
```

Both freshly fitted edge checks reproduced the archived counts on all 275 breakfast-box photographs. Combined with earlier measurements, both incremental audits matched all 1,568 count triples. All 15 pooled thresholds passed and all 575 healthy photos stayed clear. The predictions touched 937 / 940 of 993 defective photos, with mean combined Dice of 77.59% / 77.61%. This is a retrospective stage comparison. It does not show generalization to a new collection.

## Learning how far a material change extends

An outline can cover too much of the surrounding material or just a small part of a defect. The earlier control that inspected a second material with the shading detector also produced one false alarm in its second run. We kept it disabled.

The material model learns normal color and texture distributions inside recurring regions. When a patch exceeds the strongest healthy validation response, it considers two outlines. The first follows the strongest response. The second grows into neighboring pixels with similar appearance. A network learns to predict the difference in Dice between these choices from their size, contrast, boundary and overlap. Training uses healthy images with synthetic edits, including examples in which the initial response covers only part of the inserted change.

For example, the fixed area rule selected 23,304 pixels for a 1,043-pixel defect. The network selected 1,664 pixels instead and raised Dice from 8.4% to 50.9%. On another photo the initial response covered just 1,728 of 13,863 defective pixels. Including partial responses in training helped the network choose a larger outline, raising Dice from 22.2% to 85.2%. Some masks are still too large. A 1,032-pixel defect received a 9,664-pixel prediction.

| Method on breakfast boxes | Structural overlap out of 90 | Mean structural Dice (%) | Pooled structural Dice (%) |
|---|---:|---:|---:|
| Previous edge stage | 58 / 62 | 46.65 / 48.07 | 87.27 / 87.35 |
| Fixed area rule | 66 / 68 | 51.79 / 52.54 | 87.20 / 87.41 |
| Learned choice with ordinary edits | 66 / 68 | 51.64 / 52.39 | 87.52 / 87.74 |
| Learned choice including partial responses | 66 / 68 | 52.27 / 53.02 | 87.83 / 88.04 |

The extra coverage comes from proposing changes in local texture. The learned choice improves the outline after a proposal exists. The comparison rows use archived controls. Fresh fits of the last row matched all 275 box count triples in each run. Both used the same two density models and the same synthetic edits. The outline selector used seed 42 or 7.

## Checking for a missing movable part

The earlier length model asks whether a set of detected lengths is consistent. If it sees only one item where two are expected, it can lack enough evidence to evaluate a pair. The new check searches across orientations using templates learned from recurring lengths. Neural classifiers learn which candidate positions correspond to objects in healthy photographs. The check compares the count with the lowest observed healthy count for each classifier. It requires both classifiers to report a shortage before highlighting the area where missing parts could have appeared.

Each classifier alone raised one alarm on a different healthy bag. Agreement avoided both alarms. This is a shared two-model check in both runs. This initial version assumed two recurring length classes with one of each in the most frequent normal inventory. The transfer experiment below revisits that restriction. A large predicted search area for an absent object is specific to the benchmark annotation convention.

Both checks only fill empty masks. To bypass either one use `material_outlines=False` or `pose_counts=False` in `fit_scenes`. The first command below audits the material check alone after edge inspection. The second includes both additions.

```bash
for seed in 42 7
do
    python -m normal_parts.live_composition_check --without-compact --without-learned-cores --without-cores --without-gaps --without-calibrated-exchange --without-origin --without-interiors --without-breaks --without-surplus --without-overlays --without-exchanges --without-pose-counts "$seed" "${roots[@]}"
    python -m normal_parts.live_composition_check --without-compact --without-learned-cores --without-cores --without-gaps --without-calibrated-exchange --without-origin --without-interiors --without-breaks --without-surplus --without-overlays --without-exchanges "$seed" "${roots[@]}"
done
```

### Verification across five collections

Fresh pose training reproduced the archived counts on the sampled training photos, healthy validation photos and all 341 bag test photos, including the candidate overlap and area counts. Some stand-alone shortage predictions covered a large area for small defects. Preserving earlier outlines prevented those replacements in this comparison. Both incremental runs matched all 1,568 selected count triples. They kept all 575 healthy photographs clear and passed all 15 pooled thresholds.

| Measurement | Seed 42 | Seed 7 |
|---|---:|---:|
| Bag logical overlap before | 129 of 137 | 129 of 137 |
| Bag logical overlap after | 130 of 137 | 131 of 137 |
| Bag pooled logical Dice before (%) | 90.23 | 88.27 |
| Bag pooled logical Dice after (%) | 91.11 | 90.02 |
| All products pooled logical Dice (%) | 91.62 | 91.18 |
| All products pooled structural Dice (%) | 87.55 | 87.67 |
| All products pooled combined Dice (%) | 91.22 | 90.84 |
| Mean combined Dice per defective photo (%) | 78.19 | 78.24 |
| Defective photos with any overlap | 946 of 993 | 948 of 993 |

The two additional checks were fitted separately from earlier stages. The results are retrospective. Independent end-to-end retraining and evaluation on unseen products remain separate tests.

## Learning how many movable parts belong together

The first pose classifier had two foreground outputs. It would only train on a collection if the most frequent inventory had one short and one long component. It also kept at most three candidate poses. This encoded knowledge of the original collection in both training and inference.

The shortage check now learns the inventory from healthy views. It groups elongated components by recurring length, then counts how often each complete combination appears. We require a strict majority, at least two objects and evidence for every discovered length in that combination. Repeated objects of the same length share a classifier output. The classifier has one output per discovered length plus background. We keep up to one more pose than the usual number of parts. Healthy calibration and agreement between the two networks still determine shortage alarms.

On the real collection, 100 of the 120 sampled healthy bags produced the same inventory. The two inferred lengths were 113.55 and 165.29 pixels on the evaluation grid. A single recurring region appeared in 82 of 112 sampled bottles. It did not qualify as a collection of multiple movable parts.

### Transfer experiment

Run `python -m normal_parts.pose_transfer` to generate synthetic photographs in memory. Each training collection has 32 complete examples and 10 separate healthy calibration examples. The parts have random positions within separate cells and random orientations. Their lengths are inputs to the renderer only. The detector receives images. The original two-length rule rejects both collections before training.

| Normal inventory | Held-out complete examples | Missing-part examples | Correct shortage alarms | False alarms |
|---|---:|---:|---:|---:|
| Two equal lengths | 20 | 20 | 20 | 0 |
| Two short, one medium and one long | 20 | 60 | 60 | 0 |

We removed one component of each distinct length in turn. Each group uses the same 20 held-out scene seeds so the comparisons are paired. Both classifiers recovered the correct number of parts of each length on all 120 examples. These are count and alarm tests. They do not measure pixel localization or establish transfer to a new real product.

Only the shortage check has this more general inventory learner. The separate pair compatibility and continuity checks still require a pair. The detector also relies on visible, elongated shapes with sufficiently similar scales and separable positions. These synthetic scenes contain no overlapping components.

Fresh training of the generalized shortage check on the five real collections preserved eligibility and reproduced the stored training, validation and test observations exactly. Only screw bags qualified. This change broadens what the check can learn while leaving the measured benchmark performance unchanged.

## Detecting a substitution with the correct total count

A detector that knows only how many parts are present cannot identify a substitution. We now compare the observed count of each length class with the inventory learned from healthy views. Two pose classifiers must identify the same single surplus and single deficit. The weakest classification margin must exceed the strongest such error on the healthy reference photographs.

Identical objects can be interchangeable. If there are two short objects where one should be long, the photograph alone need not reveal which one was exchanged. We mark the segment at the free end of each plausible candidate that would change if its length were corrected. The check learns which end to hold fixed from normal examples in both directions. Longer components can extend beyond the first sampled patch, so we also sample directly from the opposite end.

### Held-out synthetic substitutions

The four-part collection has two short parts, one medium and one long. We tested all six ordered substitutions using 20 paired scene seeds per substitution, plus 20 complete controls. All images contain four parts. The target mask includes every interchangeable candidate's changed segment. The generator provides these masks only for scoring. Mean Dice includes zeros for missed images.

| Method | Alarms on 120 substitutions | Mean Dice (%) for seeds 42 / 7 |
|---|---:|---:|
| Count alone with perfect counts | 0 | 0 / 0 |
| Learned inventory and initial poses | 115 | 75.66 / 73.98 |
| Require majority overlap between initial outlines | 111 | 72.93 / 73.05 |
| Learn the endpoint direction | 115 | 78.37 / 78.86 |

All three learned methods left the 20 complete controls clear. These simple synthetic scenes demonstrate the standalone check. They do not measure performance on photographs of unfamiliar products.

### Real screw bags

We evaluated the standalone substitution check on 122 healthy, 137 logically defective and 82 physically damaged bags. The same 40 logical photos triggered the initial and direction-aware methods. Mean Dice over all 137 logical photos rose from 15.94% / 10.70% to 22.38% / 22.82%. This specialized check alone misses most other logical problems. Both methods also flagged one healthy bag. Suppressing predictions when repeated contours indicated a complete normal set prevented the false alarm but still let a physical defect through.

Using that last method to overwrite previous masks lowered structural Dice to 84.77% / 85.08%. We therefore tested two further restrictions. The contour groups must independently show the same length counts as the classifiers. The new outline must cover more than half and less than twice the previous area. This preserves empty masks and protects large search areas from unrelated local replacements. These choices used development feedback.

| Incremental measurement | Seed 42 | Seed 7 |
|---|---:|---:|
| Bag mean logical Dice before (%) | 75.53 | 75.01 |
| Bag mean logical Dice after (%) | 79.14 | 79.61 |
| Bag pooled logical Dice after (%) | 91.29 | 90.26 |
| Bag structural Dice unchanged (%) | 85.19 | 85.52 |
| Outlines improved out of 34 | 28 | 29 |
| Outlines worsened out of 34 | 6 | 5 |
| Largest loss in percentage points | 17.29 | 15.66 |
| Mean combined Dice per defective photo across all products (%) | 78.69 | 78.88 |

Both incremental runs kept all 575 healthy photographs clear and passed all 15 pooled thresholds. Overlap counts stayed at 946 / 948 of 993. The effect is on boundary accuracy. These are retrospective measurements with previously fitted stages. Separate end-to-end fits through the earlier relationship stage also passed all 15 thresholds on both seeds.

Run the synthetic experiment, the standalone photo controls and the independent proposal recount with the following commands. The proposal command writes JSON to standard output for comparison with `normal_parts_pose_exchange_results.json`. The final command checks the complete selection against the archive. Use `exchanges=False` in `fit_scenes` to omit the revision.

```bash
python -m normal_parts.pose_transfer
python -m normal_parts.pose_transfer --root "${roots[2]}"
python -m normal_parts.pose_exchange_check --without-offsets "${roots[@]}"
for seed in 42 7
do
    python -m normal_parts.live_composition_check --without-compact --without-learned-cores --without-cores --without-gaps --without-calibrated-exchange --without-origin --without-interiors --without-breaks --without-surplus --without-overlays --without-offsets "$seed" "${roots[@]}"
done
```

Two fits reproduced all 35 proposed count triples per seed on the bag collection. The area comparison retained 34 revisions and rejected a small proposed replacement for a whole-region warning. Both incremental audits matched all 1,568 selected count triples. Overall pooled logical Dice was 91.68% / 91.26% and pooled combined Dice was 91.28% / 90.91%. The archived counts are used by the audit only.

## Correcting the starting point of a substitution outline

The previous stage could recognize the right length change while placing its ends a few pixels away from the part. We tested replacing the estimated centers with visible contour centers. Mean Dice on the 35 proposals fell by 1.76 / 2.78 points for seeds 42 / 7. A contour can include neighboring objects.

We instead take aligned views of healthy objects with a consistent inventory. We move and rotate the view by known random amounts and train a small convolutional network to predict those offsets. The reference poses come from recurring contours, so they can be imperfect. Two networks with fixed initializations share the same 6,304 training examples. Each evaluation seed uses their average.

On 3,136 synthetic perturbations of separate healthy validation views, mean absolute error along the part fell from 0.1720 to 0.0455 in units of the learned span (about 4.07 to 1.08 pixels). This measures recovery of injected shifts. It does not measure error against manually annotated endpoints. Without suitable examples or a reduction in validation error, the previous pose is retained.

Applying predicted shifts and rotations together caused individual losses over 13 Dice points in development. We kept only the shift along the part, preserving the original direction. This choice used benchmark feedback. The comparison below is against the previous endpoint method on the same photographs.

| Measurement | Seed 42 | Seed 7 |
|---|---:|---:|
| Improved / worsened outlines | 25 / 9 | 24 / 10 |
| Largest loss in Dice points | 1.63 | 1.51 |
| Mean logical bag Dice before (%) | 79.14 | 79.61 |
| Mean logical bag Dice after (%) | 79.32 | 79.84 |
| Pooled logical bag Dice after (%) | 91.30 | 90.27 |
| Mean combined Dice per defective photo across all products (%) | 78.71 | 78.91 |

The separate proposal fit reproduced all 35 records per seed. The incremental audit with earlier fitted stages matched 1,568 count triples per seed, passed all 15 pooled thresholds and left all 575 healthy images clear. Overlap remained 946 / 948 of 993. The correction only moves existing outlines.

The first command regenerates the count archive on standard output. The loop checks the full image pipeline against the selected counts. Add --without-offsets to either command for the previous method.

```bash
python -m normal_parts.pose_exchange_check "${roots[@]}"
for seed in 42 7
do
    python -m normal_parts.live_composition_check --without-compact --without-learned-cores --without-cores --without-gaps --without-calibrated-exchange --without-origin --without-interiors --without-breaks --without-surplus --without-overlays "$seed" "${roots[@]}"
done
```

## Translucent changes on recurring materials

After the position correction, 24 / 22 damaged breakfast boxes still had empty masks. Several photographs showed a translucent layer over fruit. The surface underneath remained recognizable. Our older band detector in `film_context.py` found two such cases using explicit parallel-edge proposals across round parts. Here we tested whether a network could propose an outline directly from appearance without those geometric search rules.

We reused the region selected by the healthy patch exercise. A convolutional network learned to segment simulated layers that reduce fine detail, brighten the surface and add a little noise. We trained two copies from fixed seeds 42 and 7. Both full pipeline runs share this pair. Four averaging widths competed on edited normal validation views. Both copies selected 17 cells on the half-resolution score map. The strongest clean validation peak at that scale set each threshold.

We then varied the rendering on the same 20 validation photos using a new draw of shapes. This is a sensitivity check on familiar validation photos. We measured the individual networks before location verification, counting misses as zero.

| Simulated overlay | Mean Dice for network 42 | Mean Dice for network 7 |
|---|---:|---:|
| Original | 83.97% | 70.51% |
| Keep underlying detail | 65.50% | 57.53% |
| Remove brightening | 52.18% | 5.83% |

The second network relied heavily on brightness. Even requiring both outlines to intersect admitted a healthy photograph and a damaged one with just 14 correctly identified pixels out of 2,128 proposed.

### Learning which responses are unusual locally

A small classifier compares raw network responses with deviations from the local normal mean, scaled by the local standard deviation. It learns from strong responses on clean validation photographs and pixels inside simulated overlays on those photographs. Its score must exceed the strongest clean response within the calibration set. We use the union only when both verified proposals overlap and the earlier mask is empty. Validation is used for fitting this classifier as well as calibration. The clean calibration scores are therefore in-sample.

| Standalone check on 275 box photographs | Healthy alarms | Structural proposals | Correct pixels / predicted pixels on photo 013 |
|---|---:|---:|---:|
| Overlapping proposals | 1 | 2 | 5,029 / 5,060 |
| With location verification | 0 | 1 | 5,029 / 5,060 |

There is a cost to this extra check. We added simulated layers to all 102 healthy test boxes using the same generator as training. With agreement alone, 87 had overlap and mean Dice was 68.05%. Requiring local verification reduced this to 83 and 65.54%. These numbers include misses. They measure performance on familiar synthetic edits, with no evidence of transfer to unseen products.

The surviving real prediction overlapped 5,029 of 6,417 annotated pixels (87.64% Dice). The earlier geometric experiment also found photo 036. This version missed it. The gain is a single case on a benchmark that informed the choice of synthetic edits and combination rules.

| Incremental measurement | Seed 42 | Seed 7 |
|---|---:|---:|
| Damaged boxes with overlap before | 66 / 90 | 68 / 90 |
| Damaged boxes with overlap after | 67 / 90 | 69 / 90 |
| Mean structural box Dice before | 52.27% | 53.02% |
| Mean structural box Dice after | 53.24% | 53.99% |
| Pooled structural box Dice after | 88.02% | 88.23% |
| All defective photographs with overlap | 947 / 993 | 949 / 993 |
| Mean combined Dice per defective photograph | 78.80% | 79.00% |

A fresh fit of the overlay stage across all five collections exactly reproduced the proposal archive. Each incremental audit matched all 1,568 count triples. Both incremental evaluations retained all 15 pooled targets and zero alarms on 575 healthy photographs. These comparisons reuse earlier fitted stages. Run the first command for the paired controls and unverified proposals, the second to regenerate the proposal archive on standard output and the loop for complete fresh fits. Use `overlays=False` in `fit_scenes` to omit the check.

```bash
python -m normal_parts.surface_film_check --raw "${roots[1]}"
python -m normal_parts.surface_film_check "${roots[@]}"
for seed in 42 7
do
    python -m normal_parts.live_composition_check --without-compact --without-learned-cores --without-cores --without-gaps --without-calibrated-exchange --without-origin --without-interiors --without-breaks --without-surplus "$seed" "${roots[@]}"
done
```

## Localizing an extra interchangeable part

Seven logical bag photographs had no correct pixels at seed 42. On two of them (058 and 060), both pose networks already found three elongated parts. The existing predictor marked a part of the wrong length. The earlier substitution check required an unchanged total count, so it could never correct these cases.

We compare the predicted counts for each learned length with the most common complete inventory in normal training images. When both classifiers find one extra instance of the same type and no shortage, the weakest classification margin must exceed zero and the strongest such error in healthy training and validation. We additionally require the recurring contours to support the surplus count for that type. No product name, physical length or object quantity is supplied.

If two parts are indistinguishable, the photo does not reveal which one was added. We mark every instance of the surplus type, consistent with the development annotations. For each learned length we estimate changes in thickness along the median aligned appearance. The median thickness is anchored to the width measured on normal images. We place these outlines using the learned poses, endpoint directions and longitudinal corrections. The count comparison, contour confirmation and rendering procedure are engineered. The pose models and normal appearance estimates are shared with the earlier checks.

### Controls on real photographs

The unconfirmed method revised 13 photos, including a physically damaged bag. Its largest individual losses were 38.42 / 42.14 Dice points. Confirming the count removed five proposals, including three helpful ones. This decision used development feedback.

| Screw bag measurement | Seed 42 | Seed 7 |
|---|---:|---:|
| Previous mean logical Dice (%) | 79.32 | 79.84 |
| Mean logical Dice without contour confirmation (%) | 83.43 | 83.78 |
| Structural Dice without confirmation (%) | 83.36 | 83.49 |
| Mean logical Dice with confirmation and constant width (%) | 82.33 | 82.75 |
| Mean logical Dice with confirmation and learned width profile (%) | 82.64 | 83.06 |
| Pooled logical Dice (%) | 91.66 | 90.63 |
| Pooled structural Dice (%) | 85.19 | 85.52 |
| Pooled combined Dice (%) | 91.54 | 90.53 |
| Mean combined Dice per defective bag (%) | 80.08 | 80.52 |
| Logical photos with overlap out of 137 | 132 | 133 |

All eight confirmed revisions improved in both runs. Two completely missed logical cases now have overlap. Across five products, the incremental evaluation reached 949 / 951 of 993 defective photos, with mean combined Dice of 79.26% / 79.44% and pooled combined Dice of 91.40% / 91.03%. All 15 pooled thresholds passed and all 575 healthy photographs remained clear. A fresh fit of this stage reproduced all 13 candidate records, including constant-width controls. Incremental replay matched all 1,568 count triples per seed. Earlier stages used existing fitted results.

### Synthetic inventories

We also trained on separate synthetic collections with two equal parts or three distinct lengths. For each collection we tested 20 complete scenes and 20 additions per unique type. The targets include all interchangeable instances. All 80 additions had overlap and all 40 complete scenes stayed clear for both seeds. Mean Dice was 87.16% / 87.01% with learned profiles and 87.15% / 87.02% with constant width. The profiles offered little advantage on these simple shapes. Objects in the generator occupy separate cells. Performance on unfamiliar real assemblies with overlapping parts remains unproven.

Use the commands below for the synthetic probe, the standalone count archive and the complete audit. Set `surplus=False` in `fit_scenes` to omit the check.

```bash
python -m normal_parts.pose_transfer --surplus
python -m normal_parts.pose_surplus_check "${roots[@]}"
for seed in 42 7
do
    python -m normal_parts.live_composition_check --without-compact --without-learned-cores --without-cores --without-gaps --without-calibrated-exchange --without-origin --without-interiors --without-breaks --without-support "$seed" "${roots[@]}"
done
```

## Learning to check the surface of an extra part

The contour check protected a physically damaged photograph but also rejected four logical cases. In three, neighboring objects complicated the outline. In the fourth, both pose classifiers assigned a short part to the long class. On a structural case a smooth rod had a similar outline to a normal threaded component. This exposed two separate problems with trusting silhouette counts.

We trained one-dimensional convolutional networks on narrow strips along automatically estimated part axes. Each position sees 17 samples across the part. Repeated healthy contours supply provisional lengths. We reverse direction, perturb the angle and shift the starting point to create a training task where the network must find which positions really belong to a part. We compare its probabilities with each learned length using soft Dice, then recount the types. Both networks must still agree on a single surplus with no shortage.

A control using raw brightness accepted the smooth rod. We instead removed a moving average to emphasize local texture. We also added paired negatives by smoothing each strip along its length and labeling it empty. This is a deliberately engineered training exercise. Smooth material may be perfectly normal on other products.

### Validation on normal bags

The detector used 2,684 training views and 1,326 validation views before adding negatives. Several views came from the same photograph. The scores below compare the predicted interval with the provisional contour interval, so they do not measure localization against real defect annotations. Each cell gives seeds 42 / 7.

| Training input | Mean soft Dice on clean views (%) | Mean predicted support on smoothed views (%) |
|---|---:|---:|
| Raw intensities | 92.39 / 92.95 | 64.00 / 63.51 |
| Local texture | 93.34 / 93.38 | 8.59 / 5.59 |
| Local texture with smoothed negatives | 92.60 / 92.85 | 1.90 / 1.15 |

The added negatives slightly reduced agreement on clean views. They made the model much less likely to accept a smooth surface. We choose a cutoff that minimizes mistakes separating the original and smoothed validation intervals. On bags, the two cutoffs were 0.3074 and 0.2873. The smooth rod scored at most 0.272 in the first network. On logical photo 056 both networks preferred the short interval, correcting their earlier classification.

### Real photographs and controlled additions

The three neural controls below use the same estimated axes and learned width profiles. Raw and texture-only controls require at least the lowest agreement observed on a complete validation inventory. The final model uses the paired cutoff above. Using the earlier cutoff with the final network gave identical decisions on real bags.

| Confirmation method | Mean logical bag Dice (%) | Pooled structural bag Dice (%) |
|---|---:|---:|
| Previous contour counts | 82.64 / 83.06 | 85.19 / 85.52 |
| Raw intensities | 82.88 / 83.20 | 83.36 / 83.49 |
| Local texture | 83.56 / 83.95 | 85.19 / 85.52 |
| Local texture with smoothed negatives | 83.80 / 84.17 | 85.19 / 85.52 |

The final network accepted 12 logical revisions, including the previous eight. All four additional revisions improved at each seed. Mean combined Dice per defective bag reached 80.81% / 81.21%. Across all five products the incremental audit matched 1,568 count triples per seed, retained all 15 pooled targets and left 575 healthy photos clear. Overall pooled Dice was 91.44% / 91.08% and mean Dice per defective image was 79.42% / 79.59%. Overlap remained 949 / 951 of 993. This is an improvement in outline accuracy on a familiar benchmark. All three archived proposal sets were independently recounted. A separate fit of the paired calibration reproduced all 12 selected records.

The synthetic probe exposed a regression on smooth parts. It used the same two inventories and scene seeds as the earlier surplus check. Each run left all 40 complete scenes clear.

| Method | Overlap out of 80 additions | Mean Dice including misses (%) |
|---|---:|---:|
| Previous contour counts | 80 | 87.16 / 87.01 |
| Texture with smoothed negatives and minimum validation score | 72 | 78.43 / 78.28 |
| Texture with smoothed negatives and paired calibration | 74 | 80.61 / 80.46 |

The paired method found all 20 additions to the collection of identical parts. It missed two of 20 for each length in the three-length collection. For example, among the shortest additions the medium part in scenes 413 and 419 failed the first network's confidence check. The second network assigned it to the longest class. Uniform surfaces remain a limitation.

The learned check replaces contour confirmation for surplus proposals when healthy examples support training and calibration. Otherwise the earlier contour check remains available. The initial candidate search, count logic and final outline projection remain engineered. The test failures informed the training task. Blind evaluation on unfamiliar products is still needed.

Use `support=False` in `fit_scenes` for the preceding method. The first two commands reproduce the synthetic controls. The third emits the archive with validation scores and proposal counts. The loop checks the full pipeline.

```bash
python -m normal_parts.pose_transfer --support-floor
python -m normal_parts.pose_transfer --support
python -m normal_parts.pose_support_check "${roots[@]}"
for seed in 42 7
do
    python -m normal_parts.live_composition_check --without-compact --without-learned-cores --without-cores --without-gaps --without-calibrated-exchange --without-origin --without-interiors --without-breaks --without-adaptive "$seed" "${roots[@]}"
done
```

## Choosing between brightness and texture

Texture helped separate screw threads from smooth distractions, but the same check rejected genuine smooth parts in the synthetic scenes. We now train both alternatives and choose the one with the smaller mean absolute length error against automatically estimated outlines on healthy validation images. These outlines are approximate. For brightness we compare each part with two nearby parallel strips and use the stronger neighboring response as a negative example. This assumes nearby strips are usually clear. Texture retains its smoothed controls.

| Healthy collection | Brightness error (pixels) | Texture error (pixels) |
|---|---:|---:|
| Real bags | 10.54 | 10.06 |
| Equal smooth lengths | 0.36 | 22.12 |
| Three smooth lengths | 0.32 | 16.19 |

At both seeds the new check located 80 of 80 additions, up from 74, and left 40 complete scenes clear. Mean Dice including misses reached 87.16% / 87.01%, matching the earlier contour baseline. On a second set of layouts it reached 87.24% / 87.14% with the same coverage and zero alarms. The second set changes arrangements within the same generator.

A fresh fit of the changed stage across five products selected texture on bags and reproduced the same 12 revisions. No other category used this check. Incremental comparison matched all 1,568 real-photo records per seed. The table gives pooled Dice for seeds 42 / 7 and counts defective photos with at least one correct pixel.

| Product | Logical (%) | Structural (%) | Combined (%) | Photos with overlap |
|---|---:|---:|---:|---:|
| Juice bottles | 88.50 / 87.83 | 86.90 / 86.84 | 88.30 / 87.70 | 233 / 233 of 236 |
| Breakfast boxes | 89.60 / 89.69 | 88.02 / 88.23 | 89.22 / 89.34 | 150 / 152 of 173 |
| Screw bags | 91.80 / 90.76 | 85.19 / 85.52 | 91.67 / 90.66 | 210 / 210 of 219 |
| Pushpins | 94.16 / 94.23 | 85.16 / 85.36 | 94.02 / 94.09 | 172 / 172 of 172 |
| Splicing connectors | 95.56 / 95.65 | 88.86 / 88.70 | 95.20 / 95.28 | 184 / 184 of 193 |
| All five | 91.85 / 91.43 | 87.67 / 87.79 | 91.44 / 91.08 | 949 / 951 of 993 |

All 575 healthy photos stayed clear. Giving each defective photo equal weight yields 79.42% / 79.59% combined Dice. Breakfast boxes account for 23 / 21 physical misses and average 53.24% / 53.99% structural Dice. This is a retrospective incremental evaluation. Independent blind testing remains necessary.

The first three commands reproduce the controls and stage archive. The loop runs the full comparison.

```bash
python -m normal_parts.pose_transfer --adaptive --start 400
python -m normal_parts.pose_transfer --adaptive --start 800
python -m normal_parts.pose_support_check --adaptive "${roots[@]}"
for seed in 42 7
do
    python -m normal_parts.live_composition_check --without-compact --without-learned-cores --without-cores --without-gaps --without-calibrated-exchange --without-origin --without-interiors --without-breaks --without-relabel "$seed" "${roots[@]}"
done
```

## Rechecking a seemingly complete inventory

A nearby part can make a short shaft appear long. In two missed bags both pose networks reported the expected lengths. The texture networks saw a shorter occupied interval. We now recheck apparently complete inventories when the existing prediction is empty. Both networks must have positive pose scores, confident support and agree on a single substitution. The usual exchange check also requires agreement about the projected regions.

A healthy bag exposed a false alarm in the first version. For each original type and each network we now measure the largest advantage of an alternative length over the original length on complete healthy examples. A change must exceed that value and zero. The measured short-part margins were 0.08282 and 0.07304. Neither network preferred a shorter interval on healthy long parts.

The raw check proposed five revisions. Calibration removed the healthy proposal. Two of the four remaining proposals concerned previously localized photos, including one proposal with zero correct pixels. Keeping existing predictions protected those cases. Only logical images 036 and 038 changed. At seed 42 the recovered masks covered 2,425 of 2,743 and 1,878 of 2,686 annotated pixels respectively.

| Measure | Before (42 / 7) | After (42 / 7) |
|---|---:|---:|
| Logical bags with overlap out of 137 | 132 / 133 | 134 / 135 |
| Mean logical Dice per bag (%) | 83.80 / 84.17 | 84.99 / 85.31 |
| Mean combined Dice per bag (%) | 80.81 / 81.21 | 81.55 / 81.92 |
| All defective photos with overlap out of 993 | 949 / 951 | 951 / 953 |
| Mean combined Dice per defective photo (%) | 79.42 / 79.59 | 79.58 / 79.75 |

Pooled logical bag Dice reached 91.83% / 90.79%. All structural scores stayed unchanged. The remaining logical bag misses include compact rings next to other objects. The present check only addresses length substitutions. The network estimates occupied length while the decision to revisit an empty prediction remains engineered.

A fresh fit of this stage reproduced the candidate counts. Both incremental comparisons matched 1,568 records per seed, including the uncalibrated control. The calibrated version retained all 15 pooled targets and zero alarms on 575 healthy photos. This benchmark informed development. The comparisons do not constitute a fresh end-to-end retraining or a blind evaluation.

The first command fits and measures this stage. The loop checks the whole pipeline. Use `--without-relabel` for the preceding version.

```bash
python -m normal_parts.pose_relabel_check "${roots[@]}"
for seed in 42 7
do
    python -m normal_parts.live_composition_check --without-compact --without-learned-cores --without-cores --without-gaps --without-calibrated-exchange --without-origin --without-shorter --without-interiors --without-breaks "$seed" "${roots[@]}"
done
```

## Cracks between learned regions

The material detector looks inside recurring regions. Two damaged boxes had cracks on the divider between them. To find candidate surfaces we take pixels outside the recurring material masks but close to at least two of them. The distance cutoff is one tenth of the square root of the image area. The locations come from normal images. The distance rule and synthetic damage generator are engineered.

Two small neural networks learn from normal patches and simulated narrow cuts with a neighboring highlight. We include strong local contrasts among the healthy examples because a shadow can look like a break. Both pipeline runs use the same pair of networks. We average their scores, retain positive responses up to eight and smooth them over a 13 by 13 window. We compare two decisions.

* The global check requires a peak above every healthy training and validation peak.
* The local check first subtracts the typical response at that location and divides by one plus its training standard deviation. It then applies the same maximum rule in these adjusted units.

Both checks keep the connected region above a quarter of the strongest peak and preserve earlier nonempty predictions. Location adjustment recovered a second crack. On photos 000 and 003 the adjusted masks contained 251 and 275 correct pixels out of 309 and 365 predicted. The annotations contained 352 and 363 pixels. Seed 7 already had a partial outline on 000, so only 003 changed for that run.

| Breakfast box structural measure | Previous | Global | Local |
|---|---:|---:|---:|
| Photos with overlap out of 90 (42 / 7) | 67 / 69 | 68 / 69 | 69 / 70 |
| Mean Dice per damaged photo (%) | 53.24 / 53.99 | 54.07 / 53.99 | 54.92 / 54.83 |

A fresh fit of this stage selected only breakfast boxes across the five collections. The two comparisons each matched 1,568 incremental records per seed. The local version retained all 15 pooled passes and zero alarms on 575 healthy photos. Across 993 defective photos, overlap rose to 953 / 954 and mean combined Dice to 79.74% / 79.83%. Other categories were unchanged. This check addresses two examples on a retrospective benchmark. Most remaining damage inside the food regions requires different evidence. The comparisons use earlier measurements for unchanged stages and do not establish blind performance.

Reproduce the stage archive with the first command. The loop checks the whole pipeline. Use `--without-breaks` to skip this step.

```bash
python -m normal_parts.material_breaks_check "${roots[@]}"
for seed in 42 7
do
    python -m normal_parts.live_composition_check --without-compact --without-learned-cores --without-cores --without-gaps --without-calibrated-exchange --without-origin --without-shorter --without-interiors "$seed" "${roots[@]}"
done
```

## Small injuries inside a variable material

The color and texture of a healthy edge can vary more than the center of a damaged surface. A first experiment modeled patch statistics across the entire selected material with a normalizing flow. At a three-cell averaging width, one healthy test peak reached 45.28 against a validation maximum of 25.54. The strongest peak among the 17 inspected misses was only 12.29. Simply lowering the threshold would leave the healthy response in place. This exploratory comparison also used different input descriptors, so it cannot isolate the effect of excluding edges.

We reproduced the earlier `interior_flow` experiment across five products. It selects a recurring region by learning how appearance varies and testing synthetic changes. Two neural density models learn which combinations of color and texture occur on healthy surfaces. At prediction time both must exceed their own healthy validation maxima in the same place. With the earlier fixed 22-pixel margin, the check located two previously missed injuries, 057 and 058.

### Estimating the interior from healthy examples

For each normal training image we estimate distances from the edge of a saturated region. Otsu's method separates smaller and larger positive distances. The median split across normal images was 28 pixels. We retain only pixels farther than that from both the estimated edge and the crop boundary. This replaces the fixed margin. The saturation calculation, candidate scales and decision rules remain engineered.

The broad score averages 11 by 11 cells. The fine score averages 3 by 3. When only the fine score triggers, we try a 7 by 7 outline and require its connected component to include the fine peak. Otherwise we keep the fine outline. The two networks use fixed seeds 42 and 7 together in both pipeline runs.

| Extra check on breakfast boxes | Structural photos with overlap out of 90 (42 / 7) | Mean structural Dice (%) |
|---|---:|---:|
| None | 69 / 70 | 54.92 / 54.83 |
| Broad | 71 / 72 | 56.44 / 56.35 |
| Broad with fine fallback | 72 / 73 | 56.71 / 56.62 |
| With connected expansion | 72 / 73 | 56.99 / 56.90 |

On 065 the fine outline covered 109 of 746 annotated pixels with 162 predicted. Expansion covered 363 with 729 predicted. Both versions placed a proposal incorrectly on 041. The earlier prediction already covered 3,284 of 3,703 pixels there and was preserved because we only fill empty predictions. This safeguard matters when judging these results.

A separate fit reproduced every proposal in the three comparisons. Only breakfast boxes selected this check. Incremental audits matched all 1,568 records at each seed for each comparison. The selected version left 575 healthy photos clear, retained 15 pooled passes and reached 956 / 957 of 993 defective photos with any overlap. Across five products, pooled combined Dice was 91.46% / 91.09% and mean combined Dice per defective photo was 79.92% / 80.01%. This is a retrospective stage comparison using prior measurements for unchanged stages. It does not establish independent generalization or a fresh full retraining result.

The first two commands reproduce the earlier control and the three new comparisons. The loop checks the whole pipeline. Use `--without-interiors` to skip this step.

```bash
python -m normal_parts.interior_flow "${roots[@]}"
python -m normal_parts.interior_scales_check "${roots[@]}"
for seed in 42 7
do
    python -m normal_parts.live_composition_check --without-compact --without-learned-cores --without-cores --without-gaps --without-calibrated-exchange --without-origin --without-shorter --without-learned-depth "$seed" "${roots[@]}"
done
```

## Learning which surface pixels to inspect

The earlier interior check estimated distance from a color boundary in each new image. A pale mark inside an object can create a false boundary. That can exclude the very pixels we want to inspect. On 102 healthy test photographs with a simulated circular area of color loss, the old rule excluded every edited grid point that originally qualified for inspection.

We now use the earlier distance calculation to generate training targets from healthy photographs. A small neural network predicts that distance relative to the typical interior margin from neighborhood color averages and variation at four scales. Each healthy view is paired with a copy containing randomly placed grayscale circles. Both receive the original distance targets. A second network trains only on the unmodified views. Each learns from the same sampled positions.

At inference, both networks use the surrounding appearance. The previous saturation threshold and distance transform are no longer needed to decide where to inspect a new photograph. We add the 90th percentile of positive-direction prediction errors on healthy validation images to the normalized cutoff, with a floor of zero on the correction. The paired network goes first. We consult the clean network only if the paired version leaves an empty mask. This order, the neighborhood sizes, the synthetic edits and the initial targets are still engineered. Both pipeline runs share the same two depth predictors trained with seed 42.

### Controlled color loss

We edited one region per healthy test box, centered at a randomly selected point inside the original eligible surface. The circle experiment removed all color in a radius of 10 to 24 pixels. A second experiment removed 75% of the color in rotated rectangles. The training edits used circles only. These are isolated interior checks on familiar backgrounds. Scores include misses and measure overlap with the simulated edits.

| Inspection method | Circles with overlap / 102 | Mean Dice (%) | Rectangles with overlap / 102 | Mean Dice (%) |
|---|---:|---:|---:|---:|
| Previous distance rule | 0 | 0.00 | 33 | 13.60 |
| Clean training | 6 | 1.62 | 25 | 7.59 |
| Paired training | 101 | 65.43 | 99 | 50.43 |
| Paired then clean | 101 | 65.43 | 99 | 50.43 |

### Real photographs

Paired training alone lost one previously recovered injury, 065. The clean fallback recovered it. On 057 the previous rule identified 1,093 correct pixels out of 1,413 predicted. Paired training identified 1,081 out of 1,404. Mean structural Dice per damaged box declined by about 0.006 percentage points at each seed. The improvement in the simulated tests has yet to translate into better localization on real photographs.

A fresh fit of this stage reproduced all three sets of real proposals and all circular controls. A separate recount matched the rectangle controls. The archive stores circular counts under `stress` and the second experiment under `rectangles`. Each row contains the photo key, original and retained eligible grid counts within the edit, edited pixel count, correct pixel count and predicted pixel count.

Only breakfast boxes selected this stage. All four incremental comparisons matched 1,568 real-photo records per seed. The paired then clean version preserved overlap on 956 / 957 of 993 defective photos, all 15 pooled passes and zero alarms on 575 healthy photos. These retrospective results use earlier measurements for unchanged stages. Blind evaluation and a fresh full fit of the latest version remain outstanding.

The first command measures the real proposals and circular edits. The second switches to rectangles. The loop checks the whole pipeline. Use `--without-learned-depth` for the preceding rule.

```bash
python -m normal_parts.interior_depth_check "${roots[@]}"
python -m normal_parts.interior_depth_check --rectangles "${roots[@]}"
for seed in 42 7
do
    python -m normal_parts.live_composition_check --without-compact --without-learned-cores --without-cores --without-gaps --without-calibrated-exchange --without-origin --without-shorter "$seed" "${roots[@]}"
done
```

## Measuring a part shorter than any healthy example

The largest single pixel error at seed 42 came from logical screw bag 108. A whole-bag prediction marked 159,645 pixels for a 4,501-pixel annotation. Two short screws were touching nearby hardware. Fitting an entire normal template can pull the estimated direction toward another part when the expected end is absent.

We now align the shared end of the healthy templates and let the existing neural networks estimate how far the visible part extends. At each possible endpoint we measure expected agreement with a continuous occupied interval. We choose the endpoint with the highest agreement. This allows lengths outside the learned classes. Isolated bright returns beyond the end need not extend the interval.

Both pose networks must see the expected number of parts. Healthy validation photos set the lower limit for the shortest agreed length at 106 pixels and the minimum mean occupancy along a visible part at 0.7478. We match intact parts to the expected inventory by minimizing total absolute length error. Each shortened part can account for any remaining length, so we outline the longest plausible extension. This can overestimate damage in an ambiguous group.

Both proposals must overlap by more than half the larger area. A proposal can replace an earlier mask only if that mask covers less than half the proposal or exceeds the estimated total area of the expected elongated parts. The shared-end search, assignment, overlap and replacement rules are engineered. No product name or image identifier enters the decision.

### Which checks mattered?

| Screw bag method | Logical overlap out of 137 | Mean logical Dice (%) | Pooled logical Dice (%) | Healthy alarms |
|---|---:|---:|---:|---:|
| Previous | 134 / 135 | 84.99 / 85.31 | 91.83 / 90.79 | 0 / 0 |
| Original axes with recalibrated limits | 135 / 135 | 85.60 / 85.76 | 92.74 / 92.67 | 5 / 5 |
| Shared end without occupancy check | 137 / 137 | 85.64 / 86.25 | 90.95 / 90.88 | 0 / 0 |
| Shared end with occupancy check | 137 / 137 | 86.96 / 87.57 | 92.78 / 92.72 | 0 / 0 |

Without occupancy verification the model mistook weak traces in photos 070 and 075 for surviving short parts. It replaced useful whole-bag predictions with tiny regions. Verification preserved those predictions. On 108 the final masks covered 3,055 / 3,060 correct pixels out of 4,188 / 4,174 predicted. This is a more precise outline and sacrifices some recall.

### Five-product incremental audit

Both seeds reached some correct overlap on all 561 logical cases. A single correct pixel qualifies. Logical Dice measures the accuracy of the whole outline. Ten logical photos at seed 42 and nine at seed 7 still scored below 50% Dice. The weakest outlines were on connectors and breakfast boxes.

| Product | Logical Dice (%) | Structural Dice (%) | Combined Dice (%) | Mean combined Dice per defective photo (%) |
|---|---:|---:|---:|---:|
| Juice bottles | 88.50 / 87.83 | 86.90 / 86.84 | 88.30 / 87.70 | 83.41 / 82.84 |
| Breakfast boxes | 89.60 / 89.69 | 88.09 / 88.30 | 89.24 / 89.35 | 70.54 / 70.90 |
| Screw bags | 92.78 / 92.72 | 85.19 / 85.52 | 92.63 / 92.58 | 82.78 / 83.34 |
| Pushpins | 94.16 / 94.23 | 85.16 / 85.36 | 94.02 / 94.09 | 84.04 / 84.34 |
| Splicing connectors | 95.56 / 95.65 | 88.86 / 88.70 | 95.20 / 95.28 | 78.54 / 78.70 |
| All five | 92.18 / 92.09 | 87.71 / 87.83 | 91.75 / 91.68 | 80.19 / 80.33 |

All 15 pooled targets passed at both seeds. The final check kept all 575 healthy photos clear. Each run reached 959 of 993 defective photos. All 34 misses involved physical damage. The mean is just above 80% across the five collections, with breakfast boxes and connectors still below 80% individually. This retrospective comparison uses previous measurements for unchanged stages. Benchmark failures influenced the investigation. Independent blind evaluation remains necessary.

A fresh fit of the changed stage across all five collections reproduced all 26 original-axis, 25 unchecked and 23 verified proposal records. For each of the three variants we matched 1,568 incremental pixel-count records per seed. The new stage applied only to screw bags. This comparison does not represent a new full retraining of every stage.

The first command measures the three proposal sets. The loop checks the whole pipeline. Use `--without-shorter` for the preceding version.

```bash
python -m normal_parts.pose_shorter_check "${roots[@]}"
for seed in 42 7
do
    python -m normal_parts.live_composition_check --without-compact --without-learned-cores --without-cores --without-gaps --without-calibrated-exchange --without-origin "$seed" "${roots[@]}"
done
```

## Learning where a patch belongs

In breakfast boxes 045 and 046 the previous outlines covered only a small portion of the misplaced food. A patch can look ordinary in another compartment. We trained a small network to guess which recurring region supplied each patch. Its training labels come from regions discovered through predictable changes between healthy images. It sees color, brightness and texture statistics at three scales. It receives no coordinates or product names.

The classifier samples 384 patches per region per training photo. At inference we measure the probability assigned to other regions. We find the largest connected group above 50% disagreement in each region on a quarter-resolution grid. The largest such group in healthy validation photos sets a reference size for that region. When a group exceeds three times that size, we resize the region's whole disagreement field and threshold it at 50%. This keeps smaller disconnected fragments of the same spill. We replace an existing nonempty outline only if the proposal is more than 50% larger. Both margins are engineered. The replacement compares areas and does not guarantee spatial agreement.

### Why use a margin?

Using the healthy maximum directly produced proposals on 12 / 6 healthy boxes at seeds 42 / 7 before the nonempty check. It also replaced two useful damage outlines with unrelated regions on photos 050 and 054 at both seeds. Tripling the reference eliminated those two failures and all healthy proposals on this benchmark.

| Breakfast box check | Mean logical Dice (%) | Mean structural Dice (%) | Mean combined Dice (%) | Defective photos with overlap |
|---|---:|---:|---:|---:|
| Previous | 85.24 / 86.10 | 56.98 / 56.89 | 70.54 / 70.90 | 155 / 156 |
| Healthy maximum | 86.19 / 86.44 | 55.67 / 55.44 | 70.31 / 70.31 | 153 / 154 |
| Three times maximum | 86.17 / 86.44 | 56.98 / 56.89 | 70.99 / 71.07 | 155 / 156 |

At seed 42, Dice on logical photos 045, 046 and 047 rose from 37.17%, 36.72% and 60.95% to 70.76%, 70.53% and 70.27%. At seed 7, 045 and 047 improved and 046 stayed unchanged. Structural photo 014 fell from 74.11% to 73.75% because the extra area included too many healthy pixels.

### Incremental five-product results

Only breakfast boxes qualified. The other four products retain the preceding results.

| Collection | Pooled logical Dice (%) | Pooled structural Dice (%) | Pooled combined Dice (%) | Mean combined Dice (%) |
|---|---:|---:|---:|---:|
| Breakfast boxes | 89.67 / 89.71 | 88.09 / 88.28 | 89.29 / 89.37 | 70.99 / 71.07 |
| All five | 92.20 / 92.10 | 87.71 / 87.82 | 91.76 / 91.68 | 80.27 / 80.35 |

Eight logical photos scored below 50% Dice at each seed, down from ten and nine. Both runs retained all 15 pooled passes, 959 of 993 defective photos with overlap and 575 clear healthy photos. The 34 complete misses remain.

We fitted the new stage on all five collections. A separate prototype reproduced all 31 / 34 selected proposal counts. Incremental replay matched all 1,568 records at each seed, reusing earlier stages. The margin comparison used known test failures. Blind evaluation and full retraining remain separate checks.

The first command in the loop prints the proposal archive for each seed. The second runs the entire pipeline. Use `--without-origin` for the preceding version.

```bash
for seed in 42 7
do
    python -m normal_parts.material_origin_check --seed "$seed" "${roots[@]}"
    python -m normal_parts.live_composition_check --without-compact --without-learned-cores --without-cores --without-gaps --without-calibrated-exchange "$seed" "${roots[@]}"
done
```

## When a weak extra guess hides a length substitution

On screw bags 006 and 037, one pose network proposed a third elongated part. The other network found the usual two. The count disagreement prevented a length comparison even though both networks and the independent outlines agreed on the lengths of the leading two parts.

We now sort out weak extra guesses using healthy observations. Each network ranks candidate poses by the difference between its part and background scores. For the inventory size learned from normal images, we compare the weakest last expected score with the strongest first surplus score. If the two ranges separate, their midpoint sets the cutoff. The two networks supplied five and seven healthy surplus examples and learned cutoffs of 0.184 and −0.424. A score of 0.03 on 006 and −3.60 on 037 fell below the respective limits.

Only the substitution check can ignore a single unmatched proposal below its cutoff. The original observations remain available to detect actual surplus items. A shared extra guess, overlapping calibration ranges or missing surplus examples leave the counts alone. Independent contour confirmation and earlier area checks still apply.

### What changed?

| Measurement | Seed 42 | Seed 7 |
|---|---:|---:|
| Logical Dice on 006 before → after (%) | 47.39 → 86.06 | 47.39 → 91.01 |
| Logical Dice on 037 before → after (%) | 26.66 → 86.85 | 26.66 → 86.93 |
| Mean screw bag logical Dice before → after (%) | 86.96 → 87.68 | 87.57 → 88.33 |
| Pooled screw bag logical Dice (%) | 92.82 | 92.76 |
| Mean combined Dice per defective bag (%) | 83.24 | 83.81 |
| All five pooled logical Dice (%) | 92.21 | 92.11 |
| All five pooled structural Dice (%) | 87.71 | 87.82 |
| All five pooled combined Dice (%) | 91.77 | 91.69 |
| All five mean combined Dice per defective photo (%) | 80.37 | 80.46 |

The unrestricted control that always kept only the expected number of highest scores produced the same two additional proposals after contour confirmation. This benchmark therefore shows the benefit of reconsidering count disagreements. It does not establish an accuracy advantage for the learned cutoff over truncation. We retain the cutoff to preserve strong evidence of genuine extra objects.

A fresh fit of the exchange stage across all five collections reproduced the 35 previous proposal pairs and added exactly the two above. Only screw bags qualified. Replaying all downstream stages matched 1,568 incremental records per seed. All 15 pooled targets held, 575 healthy photos stayed clear and 959 defective photos retained overlap. Six logical cases per seed remained below 50% Dice, down from eight. Benchmark failures guided development. Independent evaluation is still needed.

The first command reproduces the calibrated proposals. The loop checks the full pipeline. Use `--without-calibrated-exchange` for the preceding version.

```bash
python -m normal_parts.pose_exchange_check --calibrate "${roots[@]}"
for seed in 42 7
do
    python -m normal_parts.live_composition_check --without-compact --without-learned-cores --without-cores --without-gaps "$seed" "${roots[@]}"
done
```

## Reconstructing missing sections of a learned path

On connector 006 the earlier prediction covered only 102 / 118 of 1,210 annotated pixels. The path network already responded weakly across most of the break. Its usual position estimate normalizes scores across each column, forcing the positions to share a total probability of one even where the entire path is absent.

We now retain the maximum unnormalized network score in each column. The smallest peak across healthy training and validation images sets the floor. We take the longest contiguous interval below that floor, require a length of at least one estimated path width and interpolate between the visible ends. The learned path orientation and width determine the drawing coordinates.

### Measuring how far the network sees into a gap

The network can use neighboring material to predict a few columns inside a missing section. We hid a random length of each healthy track by copying pixels from nearby rows. The median inward endpoint error on 360 training photos suggested extending each end by three / five half-resolution columns. We keep this correction only if it reduces mean absolute endpoint error on separately altered validation photos.

| Measurement | Seed 42 | Seed 7 |
|---|---:|---:|
| Synthetic validation gaps measured | 60/60 | 60/60 |
| Mean absolute endpoint error in original pixels before | 6.02 | 8.38 |
| Mean absolute endpoint error in original pixels after | 2.98 | 2.02 |
| Logical 006 Dice before (%) | 13.92 | 15.92 |
| Logical 006 Dice with unextended gap (%) | 90.83 | 84.43 |
| Logical 006 Dice with corrected gap (%) | 94.36 | 92.12 |
| Mean connector logical Dice before (%) | 86.13 | 86.66 |
| Mean connector logical Dice after (%) | 86.87 | 87.36 |
| Mean connector combined Dice after (%) | 78.96 | 79.09 |

The raw outline must exceed twice the area of a nonempty previous prediction. Checking the extended area instead would have made logical 000 worse at seed 7. A standalone proposal on healthy 093 at that seed had no previous warning and was ignored. The rule cannot recover an empty prediction. It assumes one dominant gap with visible ends and uses an engineered area comparison.

### Five-product incremental check

Only connectors qualified. Each seed produced 12 raw and 12 corrected proposals. The independent computation matched their pixel counts. Replaying all subsequent stages for both variants matched all 1,568 records at each seed. Only logical 006 changed in the final predictions. Five logical photos per seed still score below 50% Dice. The 34 physical misses and 575 clear healthy photos are unchanged.

| Five products | Seed 42 | Seed 7 |
|---|---:|---:|
| Pooled logical Dice (%) | 92.21 | 92.11 |
| Pooled structural Dice (%) | 87.71 | 87.82 |
| Pooled combined Dice (%) | 91.77 | 91.69 |
| Mean combined Dice per defective photo (%) | 80.45 | 80.54 |
| Pooled targets passed | 15/15 | 15/15 |

These incremental results reuse previous measurements for unaffected stages. The investigation was prompted by a known test case and remains retrospective. The first command below fits the path check. The second runs the whole pipeline. Use `--without-gaps` to reproduce the preceding version.

```bash
for seed in 42 7
do
    python -m normal_parts.path_gap_check "$seed" "${roots[@]}"
    python -m normal_parts.live_composition_check --without-compact --without-learned-cores --without-cores "$seed" "${roots[@]}"
done
```

## Separating surface damage from shadows between touching items

Breakfast boxes accounted for 18 / 17 of 34 completely missed physical defects. Several were local changes in the fruit surface. A trial using directional edge energy responded strongly to healthy shadows between adjacent items. A distance threshold alone can treat the junction of two touching items as part of one continuous interior.

We locate peaks in the distance from the edge of the material. The distance at a peak estimates the radius of a local interior. We subtract a margin estimated from healthy images and sample within these smaller circles. The camera coordinates and number of items are unknown to the model. The circular approximation, sampling scales and margins are engineered.

Two neural density models learn the joint distribution of brightness, color differences, signed changes across four smoothing scales and local texture from these interior samples. The sign distinguishes lighter and darker changes. Both models must exceed their respective healthy validation peaks at the same location. Only previously empty predictions can change. Both evaluation seeds use the same pair of density models.

### How much context to include

The first three checks use the same fitted models and recalibrate each search region. The wider search reduces the margin around local peaks by a quarter while keeping the original distance threshold. The last two checks use that same trigger and allow an outline to extend beyond the core only if its connected region includes the triggering peak.

| Breakfast box check | Physical photos with overlap out of 90 | Mean structural Dice (%) | Pooled structural Dice (%) |
|---|---:|---:|---:|
| Previous | 72 / 73 | 56.98 / 56.89 | 88.09 / 88.28 |
| Distance threshold alone | 72 / 73 | 56.98 / 56.89 | 88.09 / 88.28 |
| Core search | 73 / 74 | 57.46 / 57.36 | 88.11 / 88.30 |
| Wider core search | 74 / 74 | 57.57 / 57.36 | 88.11 / 88.30 |
| Extend using the full margin | 74 / 74 | 57.96 / 57.46 | 88.08 / 88.31 |
| Extend using the existing broad texture window | 74 / 74 | 57.83 / 57.44 | 88.13 / 88.31 |

We chose the last method. The full margin gave higher mean Dice but included 3,967 healthy pixels on photo 036 and reduced pooled structural Dice at seed 42. The smaller window included 941 healthy pixels and improved both measures over the previous version. The recovered outlines remain incomplete. Photo 036 covered 1,111 of 6,525 annotated pixels at seed 42. Seed 7 already had a prediction there. Both runs recovered 757 of 2,029 annotated pixels on 067.

### Five-product incremental results

| Measurement | Seed 42 | Seed 7 |
|---|---:|---:|
| Defective photos with overlap | 961/993 | 960/993 |
| Physical defects with no overlap | 32 | 33 |
| Healthy alarms | 0/575 | 0/575 |
| Pooled logical Dice (%) | 92.21 | 92.11 |
| Pooled structural Dice (%) | 87.73 | 87.83 |
| Pooled combined Dice (%) | 91.77 | 91.70 |
| Mean combined Dice per defective photo (%) | 80.53 | 80.59 |
| Pooled targets passed | 15/15 | 15/15 |

A fresh fit matched all 69 proposal records across the five variants. Only breakfast boxes qualified. Each variant matched all 1,568 incremental pixel-count records at both seeds. Unchanged stages reuse earlier measurements. Test failures influenced the choices, so these results remain retrospective.

The first command below fits the new stage on all five collections. The loop checks the full pipeline. Use `--without-cores` for the preceding version.

```bash
python -m normal_parts.surface_core_check "${roots[@]}"
for seed in 42 7
do
    python -m normal_parts.live_composition_check --without-compact --without-learned-cores "$seed" "${roots[@]}"
done
```

## Replacing circular interiors with learned estimates

The preceding surface check drew smaller circles inside local distance peaks. That assumption made it difficult to follow irregular boundaries and partly transparent damage. We tested replacing it with the two existing neural networks that estimate distance to the material boundary from surrounding color and texture.

We reuse both fitted networks. One sees ordinary images and copies with local color removed during training. The second sees only ordinary images. Both predict distances derived from healthy material masks. The networks learn which surroundings indicate an interior, including when a patch loses its color. They require no supplied object centers or radii.

Simply changing the search area left a mismatch with the samples used to train the appearance model. We now also use the first network to select healthy training patches for the signed contrast model. The same model then scores both search regions. Healthy validation photos calibrate each search separately. The second search can fill only an empty prediction. The default pipeline no longer uses the circular approximation in this check. Color-based training targets, feature scales, search order and thresholds remain engineered.

### Which choices helped?

| Breakfast box check | Physical photos with overlap out of 90 | Mean structural Dice (%) | Pooled structural Dice (%) |
|---|---:|---:|---:|
| Previous circular search | 74 / 74 | 57.83 / 57.44 | 88.13 / 88.31 |
| Learned search with 7-cell window | 73 / 74 | 57.45 / 57.35 | 88.11 / 88.30 |
| Learned search with 11-cell window | 74 / 75 | 58.24 / 58.15 | 88.15 / 88.34 |
| Both learned searches with 11-cell window | 75 / 75 | 58.83 / 58.15 | 88.22 / 88.34 |

Both runs recovered 1,482 of 2,391 damaged pixels on photo 047 with 66.71% Dice. For 036 at seed 42, the second network improved Dice from 25.91% to 52.41%. The earlier prediction at seed 7 stayed in place. On 067 the predicted outline shrank too far and Dice declined from 49.85% to 46.69% in both runs.

### Five-product incremental results

| Measurement | Seed 42 | Seed 7 |
|---|---:|---:|
| Defective photos with overlap | 962/993 | 961/993 |
| Physical defects with no overlap | 31 | 32 |
| Healthy alarms | 0/575 | 0/575 |
| Pooled logical Dice (%) | 92.21 | 92.11 |
| Pooled structural Dice (%) | 87.79 | 87.86 |
| Pooled combined Dice (%) | 91.78 | 91.70 |
| Mean combined Dice per defective photo (%) | 80.62 | 80.65 |
| Pooled targets passed | 15/15 | 15/15 |

Only breakfast boxes qualified in the five-collection fit. A fresh fit and a separate evaluation with shared models matched the prototype on all 46 proposal records. Each of the three configurations matched 1,568 incremental pixel-count records per seed. The two depth networks and the density ensemble use fixed initializations, so these two pipeline seeds do not independently vary the new stage. Unaffected stages reuse prior measurements. Known test failures guided this work. Blind evaluation remains necessary.

The first command measures the three proposal sets. The loop checks the whole pipeline. Use `--without-learned-cores` for the preceding circular search.

```bash
python -m normal_parts.surface_depth_check "${roots[@]}"
for seed in 42 7
do
    python -m normal_parts.live_composition_check --without-compact "$seed" "${roots[@]}"
done
```

## Learning outlines when two inventory checks disagree

Screw bag 047 contains three nuts and two washers. The first neural detector found all five components. A later check replaced its outline with unexplained texture. A second detector that samples brightness along rays saw a normal count and left that inaccurate prediction in place.

We now estimate a footprint for each type discovered by the neural inventory. We take the most frequent vector of predicted counts in healthy training images. We group patches by their predicted type, align them to their average three times and separate the brighter material from its surroundings using Otsu's method. This gives a distinct outline for each type without drawing a circle of a preset radius.

We reconsider a nonempty prediction only when the radial check reports a normal inventory. Exactly one extra part must be present, with no shortage of another type. The weakest accepted part score must exceed the strongest spare detection in all healthy training and validation images. In 047 the scores were 6.15 / 6.73 against limits of 3.17 / 4.92. All instances of the surplus type are plausible, so we align and outline each one. The disagreement rule, bright-material assumption and translation search remain engineered. The upstream type classifier still uses balanced counts during training.

### Controls and limitations

| Screw bag 047 | Seed 42 Dice (%) | Seed 7 Dice (%) |
|---|---:|---:|
| Previous final outline | 26.47 | 26.03 |
| Original typed circles before texture review | 76.63 | 76.63 |
| Aligned healthy footprints | 88.03 | 87.54 |

For a translation check we shifted each of the four strongest detections on 60 healthy validation images by two detector-grid pixels in each of four cardinal directions. Alignment returned to the original location in 957 / 949 of 960 trials. Mean residual displacement was 0.0044 / 0.0115 grid pixels. This measures stability relative to the original alignment. It cannot establish the true component boundary.

Fresh fits across all five collections matched the independent prototype on all 11 / 8 candidate outlines. Only screw bags qualified. On 047 we also checked the preceding masks, radial decision, template counts and subsequent rim decision with previously fitted models. The disagreement rule changed only this photo. The comparison therefore offers limited evidence about other products or more complex disagreements.

### Five-product incremental results

| Measurement | Seed 42 | Seed 7 |
|---|---:|---:|
| Mean logical Dice per defective bag (%) | 88.13 | 88.78 |
| Pooled logical Dice across all five (%) | 92.22 | 92.12 |
| Pooled structural Dice (%) | 87.79 | 87.86 |
| Pooled combined Dice (%) | 91.79 | 91.71 |
| Mean combined Dice per defective photo (%) | 80.68 | 80.71 |
| Pooled targets passed | 15/15 | 15/15 |

Four logical photos at each seed still scored below 50% Dice. All 561 logical cases retained overlap. The 31 / 32 complete physical misses and 575 clear healthy photos were unchanged. Full replay from the historical counts matched all 1,568 records at both seeds. Unchanged stages reuse previous measurements. This retrospective development benchmark still needs independent blind validation.

The first command measures the footprint proposals before radial review. The second runs the entire pipeline. Use `--without-compact` for the preceding version.

```bash
for seed in 42 7
do
    python -m normal_parts.compact_support_check "$seed" "${roots[@]}"
    python -m normal_parts.live_composition_check "$seed" "${roots[@]}"
done
```

## Learning unequal inventories from normal groups

The radial identity network used to push the sum of its signed part scores toward zero. That favored equal quantities and excluded odd totals. A second training objective now minimizes variation of the sum between healthy groups while rewarding differences between individual parts. We learn the most frequent positive count from training. Both types must occur in that mix and a majority of groups must match. Healthy validation agreement must reach 95%. For even totals the equal-count model also competes and wins ties. A surplus is measured relative to each type's expected count, so even the less common type can be in surplus.

Run the simulation with one CPU thread per numerical library.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m normal_parts.inventory_mix_check .artifacts/cross/screw_bag
```

The existing equal-count model fitted on real healthy training bags supplies approximate labels for constructing simulated groups. We shuffle whole descriptors and hide the labels from the learner. We draw 360 training groups from training photographs. The first 30 validation photographs supply 30 calibration groups. The other 30 supply 100 healthy groups and 100 groups with one part replaced by the other type per scenario. Sampling uses replacement. The scenarios share source photographs and are development checks.

| Simulated mix | Old calibration matches out of 30 | New healthy accepted out of 100 | New replacements detected out of 100 |
|---|---:|---:|---:|
| 1 to 3 | 4 | 100 | 100 |
| 3 to 1 | 0 | 100 | 100 |
| 2 to 3 | Odd total excluded | 100 | 100 |
| 1 to 2 | Odd total excluded | 100 | 100 |
| 2 to 2 | 30 | 100 | 100 |

Both seeds (42 and 7) produced these results. Learned type names can swap. Only the equal control cleared the old calibration gate. This measures count reasoning given extracted features. It cannot establish localization on real unequal inventories. The radial model still assumes two types, and the separate upstream patch classifier still assumes balanced counts.

On real screw bags the radial check learned two of each type. Fresh fits reproduced the archived limits and every recorded decision and pixel count (199 and 193 records respectively). The other four collections failed the unchanged radial entry criteria. This change expands the supported inventory patterns without a measured benchmark Dice gain.

## Extending unequal counts to the patch classifier

The earlier radial change left a separate assumption in the compact object detector. Its convolutional classifier assigned equal numbers of 25 by 25 crops to each type. It could never represent three of one type and one of another.

The patch model now trains with one assignment slot for each expected instance. It first tries the previous equal-count hypotheses. If none reproduces the inventory on at least 90% of healthy validation groups, it tries unequal two-type inventories, nearest to equal first. Each candidate learns its own visual distinction without receiving individual labels. At validation the network classifies each part independently, so assigning everything to one type fails. We try both label orders. If raw patches fail, we subtract each patch mean and divide by its standard deviation with a floor of 0.01, then repeat the unequal search. The search stops at the first qualifying unequal split and abstains if all fail.

The learned quantities determine the cost of reconciling predictions with a healthy group, which parts are outlined in a surplus and the training assignments for the second classifier after recentering. Existing balanced calibrations remain readable. The search still favors equal counts, assumes fixed quantities and only considers unequal mixes of two types.

### Patch simulation

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m normal_parts.patch_mix_check .artifacts/cross/screw_bag
```

We reuse the preceding simulation design with whole image patches. A fixed detector and balanced classifier trained with seed 42 on real healthy bags supply the simulator's crops and approximate identities. Each new learner receives shuffled groups without those identities. We calibrate the substitution threshold at twice the largest healthy training or calibration penalty. Seed changes affect the new classifier. The crop pool stays fixed. Evaluation samples reuse crops from the last 30 validation photographs. A substitution changes one type while preserving the total.

| Simulated mix | Healthy accepted out of 100 | Substitutions detected out of 100 |
|---|---:|---:|
| 1 to 3 | 100 | 100 |
| 3 to 1 | 99 | 100 |
| 2 to 3 | 100 | 100 |
| 1 to 2 | 100 | 100 |
| 2 to 2 | 97 | 100 |

Both seeds produced the same totals. On the four unequal scenarios the best equal-count candidate matched at most 16 of 30 calibration groups. For 3 to 1 at seed 42 the best raw unequal candidate reached 14 of 30. A different initialization also failed the gate. Contrast normalization reached 30 of 30, with the type labels reversed. We reran that failed scenario after adding normalization. The other nine fits succeeded on the unchanged raw path. This is a retrospective simulation using approximate labels and shared source images. It does not test discovery or localization of real unequal inventories.

On real screw bags the balanced fit still passed at 59 of 60 validation images for each seed. The patch detector reproduced all 61 and 63 archived warning records including pixel counts. The other four archived discovery scores are below the unchanged 60% entry threshold. No five-product Dice improvement is claimed.

## Predicting a hidden part from nonlinear movements

The transferred occupancy network estimates which position is empty. Its candidate positions use linear regression on movements of visible parts. On normal breakfast boxes, nearby training layouts suggested that those movements contained information the regression missed. We tested a small neural network that learns a separate output for each automatically discovered position.

During training we hide each position in turn. We set its two standardized displacements to zero and supervise only that position's output. A 32-unit hidden layer learns from the remaining displacements with smooth L1 loss. At inference we associate the visible detections with the learned positions and decode the least occupied one. The training algorithm is shared. Each collection learns its own weights and number of positions.

We average squared error across the deletions from each healthy validation photograph. The new decoder must reduce average error by more than one standard error of the paired differences and win a one-sided sign test at 0.05, counting ties as losses. These are development criteria chosen after examining validation behavior. They provide no independent significance claim. When selected, we recalibrate the vacancy threshold on healthy validation photographs.

### Healthy photographs reserved for evaluation

Each entry gives root mean squared distance in pixels for seed 42 / seed 7. We compare predictions against hidden detections, which can differ from actual component centers. The validation rule selected the decoder only on breakfast boxes, winning 40 / 48 of 62 validation photographs. The screw bag model has no active spatial vacancy check, so its comparison is diagnostic.

| Collection | Hidden detections | Previous | Neural decoder |
|---|---:|---:|---:|
| Juice bottle | 188 | 9.53 / 10.19 | 9.58 / 10.21 |
| Breakfast box | 306 | 21.60 / 26.18 | 19.73 / 23.30 |
| Screw bag | 244 | 75.93 / 73.81 | 77.16 / 76.41 |
| Pushpins | 2,070 | 39.14 / 49.11 | 59.74 / 64.04 |
| Splicing connectors | 238 | 23.18 / 23.18 | 23.34 / 23.69 |

### Impact on logical localization

Four breakfast box vacancy outlines changed at each seed, all on logical defects. In the incremental five-product replay, mean logical Dice per defective breakfast box changed from 86.1675% to 86.2014% and from 86.4421% to 86.4480%. Pooled logical Dice changed from 89.6696% to 89.6792% and from 89.7077% to 89.7067%. The positional improvement is much clearer than the change in overlap. All 15 pooled thresholds still pass in the replay. The replay compares 1,568 records at each seed, reuses unchanged measurements and assumes the four new masks survive subsequent checks. The full composition command checks that assumption by evaluating fresh predictions.

Use the same five roots in the order at the start of this file. The first command compares the proposed and earlier landmark predictors and measures changed vacancy masks. The second runs the whole detector. Add `--without-decoder` to the second command to reproduce the earlier behavior.

```bash
for seed in 42 7
do
    python -m normal_parts.layout_decoder_check "$seed" "${roots[@]}"
    python -m normal_parts.live_composition_check "$seed" "${roots[@]}"
done
```

## Finding foreign material away from the connecting strip

Structural connector photo 047 contains an extra component over the mesh. The previous output was empty at both seeds. The learned path check followed the existing strip, leaving a separate object away from that path unexplained. We now examine the entire span between the supports found by the normal path model.

A small convolutional network learns to segment synthetic intrusions in healthy crops. Four crops per image supply the training pool. We overlay random ellipses with changing brightness, color and noise. The estimated strip width sets the scale of the crops, ellipses and pooling window. The network receives neither the product name nor the location of an actual defect.

We require a local average score higher than the largest on all healthy training and validation crops. The pixel threshold of 5/6 compensates for weighting positive training pixels five times as strongly. We keep the connected region at the peak and only fill empty predictions. This last rule protects existing masks but cannot correct a misplaced warning.

### Results and controls

Only splicing connectors qualified for this check across the five collections. Fresh fits agreed with the prototype on all six / seven proposals at seeds 42 / 7. Only 047 had an empty previous mask. None of the proposals came from healthy or logical test images.

| Measurement | Seed 42 | Seed 7 |
|---|---:|---:|
| Correctly outlined pixels of 2,219 | 1,489 | 1,630 |
| Predicted pixels | 2,306 | 2,494 |
| Connector structural Dice before (%) | 88.86 | 88.70 |
| Connector structural Dice after (%) | 89.04 | 88.91 |
| Mean structural Dice per damaged connector after (%) | 69.68 | 69.41 |
| Connector structural defects with overlap | 77/85 | 77/85 |
| Structural defects with overlap across all five | 402/432 | 401/432 |
| Pooled targets passed | 15/15 | 15/15 |

For a separate texture check, we placed one 15 by 20 rectangle in each of 60 validation crops. A hit requires the strongest response to exceed the fixed threshold and land inside the rectangle. Both seeds found 60 smooth median-color rectangles. Independent random RGB noise gave 23 / 59 hits. Shifting nearby material horizontally by 15 pixels gave zero hits at either seed. The check is sensitive to texture and initialization. Validation photographs also contributed to threshold calibration.

These results use incremental replay on 1,568 photographs per seed. The new network was fitted and evaluated on the images. Earlier predictions reuse previous measurements. The one recovered case motivated the experiment and cannot show how often this will work on unseen products.

```bash
for seed in 42 7
do
    python -m normal_parts.span_intrusion_check "$seed" "${roots[@]}"
    python -m normal_parts.live_composition_check "$seed" "${roots[@]}"
done
```

Use `--without-intrusions` on the second command to compare the previous detector.

### Follow-up on the masked position decoder

We independently shuffled the displacements of each discovered position across healthy training photographs and refitted the decoder. On the 306 breakfast box deletions, error rose from 19.73 / 23.30 pixels to 42.27 / 42.31. Retaining the same least-occupied choice with linear regression gave 21.33 / 25.91. Both comparisons support the value of learning the joint displacements. Fresh fits of the subsequent grid and composition checks on breakfast boxes preserved the recorded overlap and predicted pixel counts of all four changed masks at both seeds. These checks used the decoder revision before the intrusion stages.

## Recognizing breaks in an otherwise familiar pattern

The intrusion network missed every validation rectangle copied from nearby material. A small patch inside such a region can look entirely healthy. The boundary and its wider surroundings can reveal a discontinuity.

A second network now sees up to 35 by 35 pixels in the half-resolution crop, compared with 13 by 13 for the original detector. We paste material from another sample in the batch into 12 of every 16 training crops. The remaining four use the original noise corruption. Each model calibrates its own threshold on healthy crops. We run the wider check only if the previous output is empty.

### Synthetic changes on separate healthy test photographs

We shifted a 15 by 20 rectangle of original material on 119 photographs. The three experiments reuse the same photos and rectangle locations. Each cell reports seed 42 / seed 7. Mean Dice includes zeros. The original model had zero overlap in all three experiments.

| Translation in crop pixels | Images with overlap | Mean Dice (%) |
|---|---:|---:|
| 15 right | 119 / 119 | 88.82 / 86.40 |
| 12 down | 70 / 47 | 35.01 / 15.31 |
| 7 down and 11 left | 3 / 91 | 0.89 / 40.95 |

The translation uses a circular shift, so source pixels can wrap at the crop boundary. A periodic background can also make a shift nearly invisible. We used the entire rectangle as the target even when some pixels barely changed. The seed dependence on diagonal shifts is substantial.

### What contributed to the improvement?

We trained all four combinations for 700 updates. A validation hit requires the peak to clear the normal limit and fall inside the horizontally shifted rectangle. The 60 original validation photographs also set the limit.

| Training corruption | Smaller network hits | Wider network hits |
|---|---:|---:|
| Noise only | 0 / 0 | 5 / 9 |
| Copies and noise | 32 / 38 | 60 / 60 |

Both changes contributed. The wider network also has extra layers and parameters, so this comparison cannot isolate receptive field size alone.

The wider network proposed 11 / 22 real test masks, all on defective connector images with existing warnings. The five-product replay therefore changed no final benchmark predictions and retained 15 of 15 pooled targets per seed. The supported gain is on synthetic pattern interruptions. Neither the earlier aggregate Dice nor the synthetic results prove transfer to unseen products.

Use the same roots as above. The default probe uses the original network. The context probe measures the wider network alone. The comparison command trains the four variants on qualifying collections. Add `--without-span-context` to the composition audit to disable the new check.

```bash
for seed in 42 7
do
    python -m normal_parts.span_intrusion_check "$seed" "${roots[@]}"
    python -m normal_parts.span_intrusion_check --context "$seed" "${roots[@]}"
    python -m normal_parts.span_intrusion_check --contrasts "$seed" "${roots[@]}"
done
```

## Finding reflections between components

Two breakfast-box photographs (006 and 015 in the structural set) had empty predictions. The annotated regions were on the exposed tray between pieces of fruit. The learned interior check excluded both regions. A separate network trained on synthetic cuts also failed to recover the missed scratches reliably. We left that prototype out.

The new check reuses the region selected from healthy images by the existing surface classifier. Only breakfast boxes qualified among the five collections. Within that region we cluster normal pixels by brightness and saturation to estimate the exposed material. We measure local brightness peaks away from material boundaries. The strongest response across training and validation photographs sets the limit. Each connected area with a peak above the limit gets a mask, provided the earlier detector returned an empty mask.

### Why exclude material boundaries?

We calibrated both versions separately. Allowing edges produced 18 proposals, including six on healthy images. None overlapped a defect. Excluding edges produced six proposals, all overlapping structural defects. Four already had predictions. Keeping the earlier masks matters because on photo 014 the new proposal covered only 169 actual defect pixels, compared with 2,703 previously.

| Newly located photo | Actual pixels | Predicted pixels | Overlap | Dice |
|---|---:|---:|---:|---:|
| 006 | 14,560 | 18,349 | 12,085 | 73.44% |
| 015 | 6,383 | 8,955 | 6,201 | 80.86% |

### Incremental evaluation

Each cell gives seed 42 / seed 7. The proposal stage uses the existing fixed region-selection seed for both runs. We verified all 1,568 replay records per seed against the earlier counts updated with fresh predictions for the new stage.

| Measure | Before | After |
|---|---:|---:|
| Breakfast structural overlap | 75 / 75 | 77 / 77 |
| Breakfast pooled structural Dice (%) | 88.22 / 88.34 | 88.65 / 88.77 |
| Breakfast mean structural Dice (%) | 58.83 / 58.15 | 60.54 / 59.86 |
| Five-product structural Dice (%) | 87.81 / 87.88 | 88.08 / 88.14 |
| Five-product combined Dice (%) | 91.79 / 91.71 | 91.82 / 91.73 |
| Defective images with overlap out of 993 | 963 / 962 | 965 / 964 |
| Healthy alarms out of 575 | 0 / 0 | 0 / 0 |

All 15 pooled targets still passed at each seed. The edge exclusion and connected-area rules are engineered. We inspected benchmark failures during development, so independent generalization remains open. These results do not establish that the model recognizes the physical cause of the reflection.

Run `python -m normal_parts.surface_glint_check "${roots[@]}"` for the two proposal sets. Use `--without-glints` in the composition audit to reproduce the earlier path.

## Can a neural network replace the reflection edge rule?

A small network predicts brightness from the outer pixels of three squares centered on a pixel. The center is hidden from the predictor. It also learns how uncertain its prediction should be from errors on healthy examples. It scores unexpected brightness relative to this uncertainty. The existing material selection and connected-area outline still apply.

The neural check proposed 14 / 10 masks at seeds 42 / 7. Only 006 and 015 had empty earlier predictions. Both fresh fits reproduced the overlap and area counts of the edge rule for those photographs. Across five products, all 1,568 final records per seed agreed with the edge-rule replay. Dropping uncertainty scaling and recalibrating on the same healthy images lost both recoveries at both seeds.

### Why keep the existing default?

We added blurred bright ellipses to each of the 102 healthy breakfast-box test photographs. We placed one near a material boundary and another farther inside, in separate copies. The same edits were used for each method. Each cell counts how often the predicted region covered the ellipse center at seed 42 / seed 7. This checks sensitivity to a new shape and says little about outline quality.

| Distance to boundary in pixels | Existing edge rule | Neural widths 5, 11, 21 | Neural widths 13, 21, 31 |
|---|---:|---:|---:|
| 2 to under 4 | 64 / 64 | 21 / 24 | 29 / 47 |
| 10 to under 20 | 102 / 102 | 3 / 3 | 20 / 49 |

Wider rings improved synthetic sensitivity but lost both real recoveries at seed 42 and one at seed 7. This is evidence against replacing the default based solely on agreement on the current benchmark. Use `--learned-glints` in the composition audit to evaluate the narrower neural version. The wider model is available only in the probe.

```bash
for seed in 42 7
do
    python -m normal_parts.reflection_context_check "$seed" "${roots[@]}"
    python -m normal_parts.reflection_context_check --synthetic "$seed" "${roots[1]}"
    python -m normal_parts.reflection_context_check --wide --synthetic "$seed" "${roots[1]}"
done
```

## Learning how much local contrast is normal near edges

A reflection can brighten both a pixel and the ring used to predict its brightness. The earlier predictor then has little error to flag. The new network estimates expected local contrast and uncertainty from the darkest and most saturated values in three neighborhoods. The target is a pixel's brightness minus its Gaussian-smoothed brightness. Healthy examples teach the model how large a deviation is plausible near a boundary. This replaces the fixed exclusion of an entire band along every edge.

### Center hits out of 102 healthy photographs per condition

The first row repeats the previous synthetic experiment. The remaining rows change placement seed from 42 to 17 and vary the ellipse axes and added brightness. Each cell for the neural model reports training seeds 42 / 7. As before, the two distance ranges are measured in pixels from the boundary of the exposed material.

| Ellipse half axes, added brightness | Edge rule, 2–4 | Learned contrast, 2–4 | Edge rule, 10–20 | Learned contrast, 10–20 |
|---|---:|---:|---:|---:|
| 2 by 7, +40 | 64 | 99 / 95 | 102 | 102 / 102 |
| 1 by 10, +55 | 88 | 100 / 99 | 102 | 102 / 102 |
| 3 by 4, +30 | 54 | 87 / 72 | 102 | 102 / 102 |
| 2 by 7, +24 | 60 | 76 / 61 | 102 | 102 / 101 |

At seeds 13 and 83 the first condition gave 100 / 99 near the boundary and 102 / 102 farther inside. The previous narrow ring predictor found 21 / 24 near the boundary and 3 / 3 farther inside at seeds 42 and 7. The input features and prediction target both changed, so the comparison does not isolate a single cause.

### Real photographs and controls

Only the breakfast-box collection qualified. The new check proposed 12 / 9 masks and no healthy warnings. Removing uncertainty scaling and recalibrating lost both recoveries and triggered a false alarm on healthy photo 075 at both seeds. Predictions on already flagged images can be poor, so we continue to preserve existing warnings. Fresh fits at all four seeds produced the same overlap and area counts on 006 and 015. The two five-product replays matched all 1,568 previous records each and retained all 15 pooled targets. There is no measured improvement in real benchmark Dice from replacing the edge rule.

The learned contrast model is now the default. The synthetic results support this choice for reflections near edges. The faintest example shows seed sensitivity, and this experiment still uses engineered material selection, feature scales and outline extraction. A fresh end-to-end evaluation and independent generalization are separate checks.

Use `--edge-glints` or `--learned-glints` in the composition audit for the fixed edge or earlier ring versions respectively.

```bash
for seed in 42 7
do
    python -m normal_parts.reflection_context_check --contrast "$seed" "${roots[@]}"
    python -m normal_parts.reflection_context_check --contrast --synthetic "$seed" "${roots[1]}"
    python -m normal_parts.reflection_context_check --contrast --variants "$seed" "${roots[1]}"
done
```

## When a familiar material covers too much space

The missed structural defect in breakfast box 037 contained dark pixels that also occur in healthy photographs. The unusual property was the size of the connected dark region. The material identity and extent checks now share the recurring regions discovered by the network trained on changes between healthy photographs.

Inside each region we estimate the 0.5th, 1st, 2nd, 5th and 10th brightness percentiles on healthy training pixels. For each distinct brightness level, we record the largest connected area at or below it across healthy training and validation images. A new component must exceed those limits at two adjacent levels at the same location. We fill enclosed holes while staying inside the discovered region. The percentile choices, agreement rule and contour filling are engineered.

Only breakfast boxes had multiple stable regions. A control that accepted a single level warned on healthy photo 014. Requiring agreement removed that warning. Of 14 proposals, 13 already had warnings, which we preserved. Photo 037 was the only new prediction. It covered 3,383 of 4,034 annotated pixels and included 3,408 extra pixels. Its Dice was 62.50%. The extra area remains a limitation.

| Measure | Before (42 / 7) | After (42 / 7) |
|---|---:|---:|
| Breakfast structural photos with overlap | 77 / 77 | 78 / 78 |
| Breakfast mean structural Dice (%) | 60.54 / 59.86 | 61.24 / 60.56 |
| Five-product structural Dice (%) | 88.08 / 88.14 | 88.09 / 88.16 |
| Defective photos with overlap out of 993 | 965 / 964 | 966 / 965 |

The incremental audit matched 1,568 records at each seed, including all 575 healthy photos without warnings. All 15 pooled targets still passed at both seeds. The added stage itself uses a fixed region discovery procedure for both seeds. The improvement is one retrospective case.

Run `python -m normal_parts.material_shade_check "${roots[@]}"` for both proposal sets or add `--without-shade` to the composition audit to disable the check.

## Several small patches of unusual color

Breakfast box 028 contains separated dark patches. None exceeded the connected shade limits. A neural classifier trained with artificially darkened patches also produced strong responses on normal shadows. We examined whether color and spatial concentration together could distinguish this case.

The new check reuses the recurring regions learned from healthy photographs. Within each region it measures all three pairwise differences between color channels. Adding equal brightness to every channel leaves these differences unchanged unless a channel clips. For each end of each distribution we learn brightness-independent color cutoffs at tail probabilities 0.1%, 0.5% and 1%. A color must exceed the healthy maximum both in total pixel count and in a local 17 by 17 window. We average qualifying pixel masks, smooth the votes and use Otsu's method to separate the strongest concentrations.

| Check on breakfast boxes | Proposals | Healthy warnings | Actual pixels covered on 028 | Predicted pixels on 028 |
|---|---:|---:|---:|---:|
| Regional count alone | 60 | 2 | 1,708 | 1,931 |
| Local concentration alone | 40 | 3 | 1,602 | 1,815 |
| Both for the same color | 35 | 0 | 1,708 | 1,931 |

Only breakfast boxes had multiple stable regions. We retained all 34 existing warnings. The one additional mask covered 1,708 of 2,078 annotated pixels, with 223 extra pixels and 85.21% Dice. This is a statistical decision on automatically discovered regions. The color features, tail probabilities, window sizes and agreement rule are engineered.

| Incremental measure | Before (42 / 7) | After (42 / 7) |
|---|---:|---:|
| Breakfast structural images with overlap | 78 / 78 | 79 / 79 |
| Breakfast mean structural Dice (%) | 61.24 / 60.56 | 62.18 / 61.50 |
| Five-product pooled structural Dice (%) | 88.09 / 88.16 | 88.13 / 88.20 |
| Defective images with overlap out of 993 | 966 / 965 | 967 / 966 |

Both incremental replays matched all 1,568 records using fresh proposals on images with empty predictions. All 15 pooled targets passed at each seed, and all 575 healthy images stayed clear. The region selection is fixed across these seeds. Development included inspection of the missed example. Independent validation remains necessary.

Run `python -m normal_parts.material_shade_check --chroma "${roots[@]}"` for the comparison or add `--without-chroma` to the composition audit to disable the new check.

## Predicting the extent of darkening between components

A warning can touch the defect and still miss most of it. On breakfast box 030 the detector covered only 848 / 688 of 19,010 annotated pixels at seeds 42 / 7. The regional shade model suggested a much larger area. It included nearby fruit and the earlier policy preserved the small warning.

Two convolutional networks now learn the boundaries of darkening from healthy photographs. The existing surface model selects the region. We identify the bright, less saturated material between components, downsample the crop and mask by four, then vary the brightness and color of that material. Four examples per batch receive this edit. Two remain unchanged. The networks have identical parameter counts and different receptive fields, 15 and 45 pixels on the reduced grid. Each trains for 600 updates.

Both networks must mark more pixels than they did on any healthy validation image and each must touch the regional shade proposal. We use their union only when both the regional proposal and the union are larger than an existing nonempty warning. This replaces the earlier mask and may discard some earlier pixels. The decision uses area and agreement with the shade proposal, without checking overlap with the original warning.

### Real structural photo 030

| Method | Dice (%) at seed 42 | Dice (%) at seed 7 |
|---|---:|---:|
| Previous prediction | 8.54 | 6.87 |
| Entire regional shade proposal | 56.36 | 56.36 |
| Local network | 79.17 | 68.02 |
| Wider network | 77.45 | 53.03 |
| Combined outline | 83.94 | 73.77 |

The combined masks covered 16,431 / 12,917 actual defect pixels out of 20,140 / 16,010 predicted pixels. The wide model alone exceeded its normal area limit on 13 / 4 healthy test images. The regional check prevented those false alarms.

### Simulated changes on 102 healthy test photographs

We generated a second set of changes at full resolution, with blurred edges. In the partial version a randomly oriented cut through the median position of the exposed pixels limits the edit to about half the area. We scored the raw segmentations against the generated masks before applying the warning requirements.

| Mean Dice (%) at 42 / 7 | Local | Wider | Union |
|---|---:|---:|---:|
| Full exposure | 83.01 / 83.38 | 92.18 / 91.97 | 90.10 / 89.61 |
| Partial exposure | 78.57 / 75.98 | 84.62 / 85.28 | 82.61 / 81.32 |

The wider model performed best on the artificial changes. The union gave the best result on the single real correction that motivated this experiment. That difference and the seed sensitivity limit any conclusion about transfer.

### Incremental five-product results

| Measure | Before (42 / 7) | After (42 / 7) |
|---|---:|---:|
| Breakfast structural pooled Dice (%) | 88.73 / 88.85 | 89.20 / 89.23 |
| Breakfast mean structural Dice (%) | 62.18 / 61.50 | 63.02 / 62.25 |
| Five-product structural pooled Dice (%) | 88.13 / 88.20 | 88.42 / 88.43 |
| Five-product combined pooled Dice (%) | 91.82 / 91.74 | 91.85 / 91.76 |

Coverage remained 967 / 966 of 993 defective photos. Only breakfast boxes qualified for this check. Use `--without-exposure` in the composition audit to disable the correction.

```bash
for seed in 42 7
do
    python -m normal_parts.exposed_material_check "$seed" "${roots[@]}"
    python -m normal_parts.exposed_material_check --heldout "$seed" "${roots[1]}"
done
```

## Learning where a path continues inside a support

A visible wire can end close enough to its socket for exterior gap detection to stay silent. In two missed connector photos the wire color was also absent from the inspection window inside the housing. We used the exterior path to teach a classifier about the interior.

1. Estimate the spacing of repeated rows from vertical shifts of healthy support patches. Use the row nearest each exterior endpoint as a provisional occupied site.
2. Require the two sides to have matching row counts and occupied indices in at least 95% of both training and validation pairs. This matching assumption is engineered.
3. Contrast the occupied patch with other rows on its side. Find the largest connected region where that difference varies with the exterior path color. At a 640-pixel long edge the estimated spacing was 31 pixels and the learned window measured 35 by 14 pixels.
4. Normalize each patch by its own channel means and deviations. Train three classifiers with consecutive seeds on the provisional row labels. Require every score on the suspect side to fall below zero and the weakest healthy side score across all classifiers. The opposite side must have exactly one positive row across their combined scores.
5. Let a fourth classifier inspect the original color values. A positive prediction blocks an absence warning. It cannot select the partner row.
6. Mark the corresponding window only if the previous prediction is empty. A damaged site can also have weak evidence of occupancy, so replacing existing outlines risks losing accurate damage predictions.

A single normalized classifier recovered both cases but flagged healthy photo 025 at seed 42 and 048 at seed 7. Calibrating after taking the maximum over classifiers still produced two and one healthy warnings respectively. We then calibrated against the weakest individual classifier on healthy images.

This reduced the healthy warnings to one at seed 42 and zero at seed 7. On healthy 025, normalization alone gave the suspect side a maximum score of −5.87 with the first seed 42 classifier. The same architecture trained on original colors gave +0.81. This motivated the color veto. Training on original colors alone also missed structural 025 at both seeds when calibrated against healthy minima.

### Checking the role of the opposite side

We simulated empty supports on the validation set by replacing the occupied site's score with that of a neighboring empty site. Because the network scores each patch separately this is equivalent to substituting a patch after row extraction. This control does not measure robustness of the original path or support detection. We also shuffled the opposite support's scores to check whether their ordering matters.

| Validation result out of 120 support ends | Seed 42 | Seed 7 |
|---|---:|---:|
| Highest scoring row agreed with exterior label | 119 | 119 |
| Correct missing row after simulated removal | 100 | 112 |
| Correct missing row with shuffled partner | 31 | 34 |

### Incremental five-product comparison

Only splicing connectors qualified. At both seeds, a fresh fit applied to previously empty connector predictions matched the archived proposal replay across all 1,568 records. Unchanged stages reuse prior measurements. Only structural 024 and 025 changed. On 024 the predicted window overlapped 225 of 393 true pixels, giving 50.96% Dice. On 025 it overlapped 248 of 2,249, giving 18.11% Dice. Both predictions contained 490 pixels. The second outline misses much of the exterior defect. Proposal 039 had zero overlap and was discarded because a prior warning already existed.

| Measure at seeds 42 / 7 | Before | After |
|---|---:|---:|
| Connector structural photos with overlap out of 85 | 77 / 77 | 79 / 79 |
| Connector mean structural Dice (%) | 69.68 / 69.41 | 70.49 / 70.22 |
| Connector pooled structural Dice (%) | 89.04 / 88.91 | 89.06 / 88.92 |
| Five-product defective photos with overlap out of 993 | 967 / 966 | 969 / 968 |
| Five-product mean combined Dice (%) | 81.13 / 81.15 | 81.20 / 81.22 |

All 575 healthy test images remained clear and all 15 pooled thresholds passed in both replays. Test failures influenced the design, including the choice of color veto. These retrospective results need independent confirmation. The matching rule and fallback policy are still engineered.

Run `python -m normal_parts.attachment_site_check "${roots[@]}"` for both seeds. Use `--without-attachments` in the composition audit to disable the check.

## Extending an empty-site prediction along the path

The interior window accounted for just 248 of 2,249 annotated pixels on connector 025. The displaced wire and its expected route outside the support made up most of the defect.

We measured the distance between healthy paths and their occupied rows at each distance from the support. A path starting beyond the largest observed displacement must return inside the training 90th percentile before the midpoint for us to extend its outline. We follow the observed color toward the tip and estimate the missing route from the occupied row to that reunion point. For a short gap we stop at the visible tip. These decisions are engineered. The displacement ranges, typical width and path shape come from healthy images.

For the shape estimate we sampled healthy path sections in both directions. Least squares predicts the displacement at 21 relative positions from the displacement at the end. On 1,482 overlapping sections from 60 healthy validation images, mean absolute error against the tracked positions was 2.492 pixels for a constant row, 0.520 for linear interpolation and 0.495 for the fitted profile. These are correlated measurements against estimated paths. The small gain over interpolation cannot explain the full change from outlining the exterior.

| Structural case | Window alone | Window and exterior | Overlap / predicted pixels |
|---|---:|---:|---:|
| 024 | 50.96% | 66.73% | 338 / 620 |
| 025 | 18.11% | 78.77% | 1,731 / 2,146 |

Both seeds gave these counts. The extension covered 1,596 more annotated pixels and added 190 incorrect pixels. Only splicing connectors qualified. The existing empty-prediction requirement preserved earlier warnings, including on 039 where the proposed extension had no correct overlap.

| Incremental result at seeds 42 / 7 | Window alone | Window and exterior |
|---|---:|---:|
| Connector mean structural Dice (%) | 70.49 / 70.22 | 71.39 / 71.12 |
| Connector pooled structural Dice (%) | 89.06 / 88.92 | 89.37 / 89.24 |
| Five-product mean combined Dice (%) | 81.20 / 81.22 | 81.28 / 81.30 |

Fresh attachment fits on previously empty connector predictions matched the proposal replay with earlier measurements retained for the other stages. All 15 pooled thresholds passed at each seed, all 575 healthy images stayed clear and six structural connector defects remained missed. Development used these two benchmark examples. Independent testing remains open.

Run `python -m normal_parts.attachment_site_check "${roots[@]}"` for the extended proposals. Add `--geometry-only` for the validation comparison or `--window-only` for the earlier proposals. Use `--without-trace-extent` in the composition audit to keep only the interior prediction.

## Learning which rows correspond across supports

The previous empty-site check copied the occupied row number from the opposite support and required equal row counts. Every healthy training pair in the connector collection followed that rule. The benchmark alone could therefore conceal a hard-coded relationship.

We now hide each endpoint in turn. A small embedding network receives the hidden side, both row counts and the occupied index on the visible side. It predicts the hidden row using provisional labels from healthy path endpoints. It can learn either direction separately and supports unequal row counts. Predictions are restricted to observed combinations. The training agreement and validation acceptance thresholds remain engineered at 95%.

For a separate control, we split the 360 healthy training photos into 288 for fitting and 72 for checking whether to enable the predictor. We scored the 120 ends of the 60 validation photos separately. We shifted the row indices and corresponding patches cyclically by one on the second support and repeated the experiment.

| Correct row predictions out of 120 | Seed 42 | Seed 7 |
|---|---:|---:|
| Original indexing | 120 | 120 |
| Copy the visible index after shifting | 0 | 0 |
| Keep the original trained network after shifting | 0 | 0 |
| Refit on shifted pairs | 120 | 120 |

Randomly shuffling partners within each row count preserved marginal frequencies and caused both fits to be rejected. These controls supply the visible row label directly. They test the learned association separately from patch recognition. The shift is a change of indexing, with no evidence of transfer to unfamiliar physical products.

Fresh attachment fits across all five collections matched the entire previous proposal report at both seeds, including simulated removal controls. There is no measured benchmark Dice change. The improvement is removal of the fixed same-row assumption. Run `python -m normal_parts.attachment_partner_check "${roots[4]}"` for the indexing control.

## Narrow scratches on a learned path

Connector defects 001 and 004 occupied only 45 and 53 pixels. The existing surface detector left both masks empty. A dark mark can also come from ordinary printing. We measured the loss of the path's characteristic color along its length, then subtracted the median loss across each local cross-section. This suppresses changes shared across the width.

The largest smoothed interior score on healthy training and validation strips was 0.480. The two scratches scored 0.671 and 0.661. Without the cross-section correction the healthy maximum was 0.670, and the two scores were 0.617 and 0.774. The correction separated the first scratch from the healthy range.

A convolutional network learns outlines from artificial slanted ellipses of varying strengths on healthy strip features. We retain only the connected prediction containing the strongest abnormal point. Fractional path samples map back to both neighboring pixel rows. The color projection, peak test and empty-mask policy remain engineered.

| Structural case | Seed 42 overlap / predicted | Seed 7 overlap / predicted | Dice (%) at 42 / 7 |
|---|---:|---:|---:|
| 001 | 39 / 46 | 41 / 51 | 85.71 / 85.42 |
| 004 | 42 / 45 | 46 / 52 | 85.71 / 87.62 |

### Synthetic controls

We added blurred slanted rectangles to each of 60 validation strips after calibration. These edits test the strip features and segmenter, excluding the path finder. The uncorrected column counts warnings anywhere. The corrected column requires an overlapping outline. Outline Dice bypasses the warning threshold and therefore overstates deployed performance on faint edits.

| Strength | Uncorrected warnings | Corrected localizations at both seeds | Mean outline Dice (%) at 42 / 7 |
|---|---:|---:|---:|
| 0.5 | 3 | 3 | 93.40 / 93.99 |
| 0.8 | 50 | 59 | 94.78 / 97.37 |

### Incremental comparison

Only connectors qualified. New proposals can be inaccurate on already flagged cases, including zero overlap on 036. The fallback changes only empty predictions. Fresh fits on previously empty connector images matched the archived proposal replay, with unchanged earlier measurements retained for each of the 1,568 records per seed.

| Measure at 42 / 7 | Before | After |
|---|---:|---:|
| Connector structural overlap out of 85 | 79 / 79 | 81 / 81 |
| Connector mean structural Dice (%) | 71.39 / 71.12 | 73.41 / 73.15 |
| Connector pooled structural Dice (%) | 89.37 / 89.24 | 89.38 / 89.25 |
| All defective photos with overlap out of 993 | 969 / 968 | 971 / 970 |
| Mean combined Dice (%) | 81.28 / 81.30 | 81.45 / 81.47 |

The replays retained all 15 pooled thresholds and zero warnings on 575 healthy images. The two real examples guided development and both concern similar materials. Independent validation remains necessary. Run `python -m normal_parts.path_scratch_check "${roots[@]}"` for the proposals and controls. Use `--without-path-scratches` to disable this stage in the composition audit.

## Learning a warning score for faint scratches

The earlier local segmenter drew good outlines on simulated faint marks when the warning threshold was bypassed. With that threshold enabled, only three of 60 faint edits produced overlapping predictions. The initial warning score used color loss at a point and its immediate neighbors.

We trained a second segmentation network on the same artificial changes to normal strips. Dilated convolutions let each prediction use 19 positions along the path and nine across it. We smooth the learned scores over a short interval and calibrate their maximum on intact training and validation strips. The local network still draws the outline. In the two real scratch cases, using the wider network alone to draw the outline lost correct pixels at both seeds. The peak search area, smoothing and calibration policy remain engineered.

### Comparing the warning methods

The first comparison repeats the earlier feature edits on 60 normal validation strips. The second edits full photos by blending a slanted patch toward gray, then estimates the path again. The same edits go through both warning methods with the same local segmenter. A localization requires overlap, and a miss contributes zero to mean photo Dice. These measurements concern this stage in isolation.

| Localizations at seeds 42 / 7 | Fixed contrast | Learned context |
|---|---:|---:|
| Faint strip edits out of 60 | 3 / 3 | 50 / 54 |
| Strong strip edits out of 60 | 59 / 59 | 59 / 59 |
| Faint photo edits out of 119 | 1 / 1 | 114 / 114 |
| Strong photo edits out of 119 | 115 / 115 | 119 / 118 |

| Mean Dice on edited photos (%) at 42 / 7 | Fixed contrast | Learned context |
|---|---:|---:|
| Faint | 0.51 / 0.51 | 81.79 / 80.05 |
| Strong | 78.38 / 79.44 | 80.84 / 81.43 |

These photo edits used all 119 healthy connector test images. They are simulated color changes related to the training task. They do not establish improved performance on real damage. Both methods used thresholds from healthy training and validation images only.

The wider network proposed 40 / 33 masks on the original connector benchmark including some inaccurate proposals on already flagged images. All 119 intact connector test photos stayed clear. The empty-prediction rule retained the same two real scratch outlines. With the viewing direction adjusted, rotating the two photos by each quarter turn also preserved those masks after reversing rotation.

Use `python -m normal_parts.path_scratch_check "${roots[@]}"` for the new comparison and `--contrast-only` for the previous report. The live composition audit accepts `--without-scratch-context` to restore the earlier warning score.

## Straight inserts in textured material

Breakfast-box structural 005 contains a thin object that resembles the shadows between cereal pieces. An initial convolutional segmenter trained on artificial lines at half resolution gave negative logits across the annotated object. A directional search at full resolution found a long dark run with relatively constant intensity and brighter material on both sides.

Pooling different materials hid this signal. The candidate scored 5.185. In the broader region including nuts, a healthy example among the first 12 training images scored 5.895. Using the material regions discovered from saturation and texture, we select the material and channel with the largest mean absolute difference between neighboring columns. The maximum healthy score there was 2.852 across 351 training and 62 validation images.

We search 72 directions using dark pixels at five positions, measure contrast and variation along the candidate, then rotate the patch into a common frame. A neural segmenter trains on artificial strips of varying length, width, position, angle and tone in normal patches. We project the connected prediction at the center back to the photo. The directional search, texture criterion and scale remain engineered.

| Validation inserts | Localized out of 62 at both seeds | Mean Dice (%) at 42 / 7 |
|---|---:|---:|
| 40-pixel centerline | 9 | 12.79 / 12.74 |
| 60-pixel centerline | 56 | 81.77 / 82.31 |

The controls use blurred strokes placed at random angles inside the selected material. Misses count as zero. The 48-pixel search span penalizes short inserts. A 32-pixel span with its own healthy limit triggered two false alarms on healthy test images, so we retained the longer span.

| Incremental result at 42 / 7 | Before | After |
|---|---:|---:|
| Dice on 005 (%) | 0 / 0 | 81.18 / 83.62 |
| Breakfast mean structural Dice (%) | 63.02 / 62.25 | 63.92 / 63.17 |
| Breakfast structural overlap out of 90 | 79 / 79 | 80 / 80 |
| Five-product overlap out of 993 | 971 / 970 | 972 / 971 |
| Five-product mean combined Dice (%) | 81.45 / 81.47 | 81.53 / 81.56 |

Only breakfast boxes qualified. The two outlines covered 248 / 263 of 283 true pixels with 328 / 346 predicted pixels. Some other proposals had zero correct pixels, including 058. We only fill empty predictions. Fresh fits on previously empty breakfast images matched the incremental replay using earlier measurements for unchanged stages. Only 005 changed. Both seeds retained all 15 pooled thresholds and zero warnings on 575 healthy images. One development case cannot establish generalization.

Run `python -m normal_parts.material_insert_check "${roots[@]}"` for the proposals and simulated edits. Use `--without-material-inserts` in the composition audit to disable the stage.

## Learning to reject shadows at shorter search lengths

A 48-pixel scan reaches beyond short objects into the surrounding material. Reducing the span to 32 pixels also makes healthy shadows look convincing. On each normal training image we align the strongest short candidate and use its central 33 × 13 pixels as a negative example. A convolutional classifier compares these patches with copies containing a synthetic strip of varying color, width and angle. Training uses 351 normal photos. Calibration includes another 62 healthy examples and requires both contrast and classifier output to exceed their respective healthy maxima, with a zero floor on the logit.

The shorter search runs only if the existing long search returns no outline. The segmentation network and the rule preserving earlier warnings stay unchanged. Search directions, spans and the synthetic defect family remain human choices.

For a separate sensitivity check we edited 102 healthy test photos per length, using a thinner stroke, different blur, color percentile and random seed. The table counts edits where the proposed outline overlaps the simulated defect. Mean Dice includes zeros.

| Length in pixels | Previous hits at 42 / 7 | With context at 42 / 7 | Previous mean Dice (%) | With context (%) |
|---|---:|---:|---:|---:|
| 36 | 4 / 4 | 34 / 38 | 3.21 / 3.15 | 28.02 / 30.76 |
| 44 | 18 / 18 | 47 / 52 | 14.62 / 14.78 | 38.44 / 42.50 |
| 52 | 77 / 77 | 77 / 77 | 63.63 / 63.37 | 63.63 / 63.37 |

Most of the shortest thin inserts still escape detection. These edits are related to the training task. The healthy photos had already been examined for false alarms during development.

| Original validation edits | Previous hits out of 62 | With context out of 62 | Previous mean Dice (%) at 42 / 7 | With context (%) at 42 / 7 |
|---|---:|---:|---:|---:|
| 40 pixels | 9 | 43 | 12.79 / 12.74 | 62.04 / 62.13 |
| 60 pixels | 56 | 57 | 81.77 / 82.31 | 83.05 / 83.63 |

Only breakfast boxes qualified. The short contrast limit of 4.522 admitted healthy photos 030 and 043. Learned verification rejected both at both seeds. The only extra real proposal was on logical 071, which already had a warning. The short outline covered just 289 / 320 of its 20,558 annotated pixels at seeds 42 / 7, so replacing that warning could be harmful.

Run `python -m normal_parts.material_insert_check "${roots[@]}"` for the archived comparison. Add `--thin` for the additional sensitivity check. Add `--without-insert-context` to either the insert or live composition audit to restore the previous search.

Fresh fits on the previously empty breakfast predictions matched the incremental replay at both seeds. All 1,568 final records per seed were unchanged from the long search, with all 15 pooled targets retained and 575 healthy photos clear. Unchanged stages reuse prior measurements. The demonstrated gain is on simulated inserts only.

## Separating paired surface marks from healthy seams

Nine of the ten remaining breakfast structural misses at seed 42 lay in the same smooth material. On 034, ordinary boundaries between items had stronger raw intensity changes than the annotated marks. We instead choose the smoothest discovered material by mean horizontal pixel difference, then search for local drops in the difference between its highest and lowest mean color channels. This reduces sensitivity to brightness changes.

A convolutional classifier trains on aligned high-contrast patches from healthy photos and artificial strokes on random patches of the same material. Training varies stroke width, length, angle, color and blur. Looking at individual scores failed. At seeds 42 / 7 the highest logit on 034 was 2.25 / 2.82, below healthy training maxima of 10.35 / 9.02.

The two marks on 034 follow a common direction. We multiply the classifier outputs after applying sigmoid to each patch, requiring both axes to pass near the other center and the centers to be separated. The threshold is the larger of 0.5 and the maximum healthy training and validation pair score. Local color thresholding outlines the central connected region of each patch. Existing predictions take priority. The search scales, alignment condition and score floor remain engineered, and inspecting 034 influenced the design.

| Pair score | Seed 42 | Seed 7 |
|---|---:|---:|
| Maximum healthy training | 0.14 | 0.38 |
| Maximum healthy validation | 0.02 | 0.01 |
| Maximum healthy test | 0.30 | 0.04 |
| Structural 034 | 0.66 | 0.54 |

On 62 validation photos with two artificial aligned marks, 21 had correct overlap at each seed, with mean Dice of 28.22% / 28.46% including misses. Rotating one stroke by a quarter turn at the same locations gave zero recoveries. This is a narrow capability. A single scratch or a differently oriented pair can still go undetected.

Two additional classifier fits at seeds 11 and 23 reused the extracted patches. Their scores on 034 were 0.744 and 0.643. Maximum scores across the 515 healthy photos were 0.095 and 0.312. These two checks assessed separation only.

Only breakfast boxes qualified in the five-product audit. The proposed masks on already flagged photos often covered only a small fraction of the annotated area. On 034 both seeds covered 159 of 195 true pixels with 219 predicted, giving 76.81% Dice.

Run `python -m normal_parts.material_marks_check "${roots[@]}"` for the proposals and edits. The live composition audit accepts `--without-material-marks` for the preceding revision.

| Incremental measurement at seeds 42 / 7 | Before | After |
|---|---:|---:|
| Breakfast structural overlap out of 90 | 80 / 80 | 81 / 81 |
| Breakfast mean structural Dice (%) | 63.92 / 63.17 | 64.78 / 64.03 |
| Five-product overlap out of 993 | 972 / 971 | 973 / 972 |
| Five-product mean combined Dice (%) | 81.53 / 81.56 | 81.61 / 81.64 |

Separate fresh fits on previously empty breakfast predictions matched both 1,568-record replays. Only 034 changed. All 15 pooled thresholds passed at each seed and all 575 healthy photos stayed clear. The replay reused existing measurements for unchanged stages. One retrospective recovery cannot establish transfer.

## Learning how many surface marks are unusual

The aligned pair rule missed every perpendicular edit despite training the classifier on rotated views. The final decision forced two centers to be more than 16 pixels apart and within 8 pixels of each other's axes. Removing only the angle check still leaves a fixed separation and requires exactly two candidates for the selected outline.

The new default scores each proposed patch independently. Overlapping positive outlines count once, with the highest score taking priority. Calibration sorts distinct positive scores in each healthy image and stores the largest observed score at each rank. If the third mark exceeds the normal third score, for example, the top three are jointly unusual. We return the largest such group. An extra mark beyond the maximum healthy count also qualifies. No pair angle or center distance enters this decision. The classifier, positive logit cutoff, candidate search and local outlining method are unchanged.

A first version learned only the largest count and the peak individual score. It recovered 034 at seeds 42 and 7 but failed at 11 and 23 because some normal images also contained two distinct positive outlines. Calibrating each rank separately preserved the evidence in the second score.

| Seed | Highest healthy first score | Highest healthy second score | Second score on 034 |
|---|---:|---:|---:|
| 42 | 10.348 | No positive second | 0.980 |
| 7 | 9.015 | No positive second | 0.292 |
| 11 | 12.037 | 1.253 | 1.470 |
| 23 | 10.852 | 0.262 | 1.035 |

The four fits reused extracted training patches. Each ranked detector covered 159 of 195 true pixels with 219 predicted on 034 and left all 102 healthy breakfast test photos clear. Seeds 11 and 23 were exploratory checks, not full five-product evaluations.

| Validation edits at seeds 42 / 7 | Aligned rule | Learned limits |
|---|---:|---:|
| Aligned hits out of 62 | 21 / 21 | 29 / 32 |
| Aligned mean Dice (%) | 28.22 / 28.46 | 36.94 / 40.36 |
| Perpendicular hits out of 62 | 0 / 0 | 30 / 32 |
| Perpendicular mean Dice (%) | 0 / 0 | 37.81 / 40.05 |

A hit here requires some correct overlap. The following comparison also checks whether the prediction touched every inserted stroke. Both decisions use identical trained weights and edits of the 102 healthy breakfast test photos. Each stroke has its own random orientation. These synthetic checks use photos examined during development.

| Randomly oriented edits at 42 / 7 | Old hits | Ranked hits | Old all strokes touched | Ranked all strokes touched |
|---|---:|---:|---:|---:|
| One | 0 / 0 | 7 / 9 | 0 / 0 | 7 / 9 |
| Two | 2 / 2 | 34 / 36 | 2 / 2 | 28 / 26 |
| Three | 12 / 10 | 55 / 54 | 1 / 1 | 23 / 23 |

For three strokes, mean Dice rose from 7.32% / 6.33% to 36.84% / 37.03%. Single marks remain difficult. A high score on one normal seam can set a very conservative first threshold. The next experiment tests whether showing those difficult examples more frequently during classifier training helps.

Run `python -m normal_parts.material_marks_check "${roots[@]}"` for the ranked comparison. The extra edit records give sample count, hits, mean Dice in percent and number touching every stroke in that order. Use `--aligned-marks` with that command or the live composition audit to restore the previous decision.

Fresh fits on empty breakfast predictions matched the two incremental five-product replays. The only recovery relative to disabling the marks stage was still 034. Final masks on the benchmark retained the same measured counts as the aligned rule, with 973 / 972 of 993 defective photos overlapping, 575 healthy photos clear and all 15 pooled thresholds met. Other stages reused earlier measurements. Proposals on already flagged examples can be very poor, including 10 correct pixels out of 624 predicted on structural 006 at seed 7. Preserving previous warnings matters.

## Learning from the strongest false candidates

A single healthy seam could produce a higher classifier score than almost any isolated artificial mark. Lowering the threshold would also admit these healthy patches. We trained a second copy of the same network with more frequent exposure to the normal examples it found most confusing.

After 200 updates, every 50 steps we rank all training candidates with the current classifier in evaluation mode. The highest-scoring 2% supply eight of the 32 negative examples per update. The other negatives are still sampled uniformly. Validation photos only enter calibration. Both classifiers use independent limits estimated from the same healthy images. The second runs on the same extracted patches only when the first produces no mask.

| Seed | Original highest healthy score | After extra sampling | Single hits out of 102 with fallback | Mean Dice (%) |
|---|---:|---:|---:|---:|
| 42 | 10.348 | 3.895 | 56 | 43.73 |
| 7 | 9.015 | 1.904 | 61 | 47.98 |
| 11 | 12.037 | 1.951 | 54 | 41.70 |
| 23 | 10.852 | 3.453 | 55 | 42.87 |

These isolated marks were simulated on healthy breakfast test photos. The earlier ranked classifier found 7 / 9 at seeds 42 / 7. A change in the raw score scale alone would not demonstrate improvement. The simulated edits compare actual outlined pixels after recalibration, including zero scores for misses. These photos have informed development.

Replacing the original classifier outright reduced coverage on structural 034 at seed 7 from 159 to 84 of 195 true pixels and missed the defect at seeds 11 and 23. Giving existing masks priority preserved the 159 correct pixels at all four seeds. All 102 unedited breakfast test photos stayed clear. The extra seeds reused candidate patches and only assessed this category.

The candidate search itself is a limitation. Of the 102 isolated edits, 65 had a candidate center inside the stroke among the first 12 candidates, compared with 90 among the first 24. Recalibrating a wider search without retraining introduced three healthy warnings at seed 7. Candidate coverage alone is insufficient to justify a wider search.

Retraining on 24 candidates and recalibrating raised isolated hits to 83 / 82, with zero / one healthy alarm at seeds 42 / 7. We retained the original 12 candidates. This comparison is exploratory and the wider search is outside the default audit.

| Simulated hits at 42 / 7 | Ranked alone | With fallback |
|---|---:|---:|
| Aligned pairs out of 62 | 29 / 32 | 47 / 47 |
| Perpendicular pairs out of 62 | 30 / 32 | 48 / 49 |
| Randomly oriented pairs out of 102 | 34 / 36 | 75 / 77 |
| Randomly oriented triples out of 102 | 55 / 54 | 71 / 76 |

The number touching every stroke in a group stayed unchanged at 28 / 26 for random pairs and 23 / 23 for triples. The gain is mainly partial coverage of additional groups.

Run `python -m normal_parts.material_marks_check "${roots[@]}"` for the main two seeds. The report compares `extra_count_rule` with `extra_mined` on identical edits. Both the marks and live composition audits accept `--without-mark-mining` to disable the fallback.

The archived proposals and baseline edits matched the previous report at both seeds. Only breakfast boxes qualified. Fresh fits on previously empty breakfast inputs matched the incremental five-product replay. Both seeds preserved all 15 pooled thresholds, zero warnings on 575 healthy photos and overlap on 973 / 972 of 993 defective photos. Unchanged stages reuse earlier measurements. Real benchmark performance did not improve.

## Widening the search with reflection averaging

The earlier search kept 12 candidates and placed a center inside only 65 of 102 simulated single marks. Keeping 24 raised candidate coverage to 90. We retained the first classifier's original 12 candidates for training, calibration and prediction. The classifier trained on difficult negatives now sees the larger set at all three stages. Both classifiers continue to train exclusively on normal photos and generated edits.

The wider classifier alone flagged a shadow beside fruit on healthy test photo 000 at seed 7. Its score was 2.003, above the 1.501 healthy limit. Reversing the patch along either local axis or both produced scores of 1.377, 0.077 and −0.219. Local direction should have little bearing on whether a mark is present. We therefore average all four logits and recalibrate on healthy training and validation photos with the same operation. This enforces reflection symmetry on the fallback score. The full pipeline still includes a directional search and an unchanged primary classifier.

| Isolated edits out of 102 | Narrow | Wide without averaging | Wide with averaging |
|---|---:|---:|---:|
| Seed 42 | 56 | 83 | 84 |
| Seed 7 | 61 | 82 | 74 |
| Seed 11 | 54 | 84 | 84 |
| Seed 23 | 55 | 63 | 68 |

The unaveraged wide version had one healthy alarm at seed 7. With reflection averaging, all 102 healthy breakfast photos stayed clear at all four seeds. All four models retained the 159 correct pixels out of 219 predicted on structural 034. Only seeds 42 and 7 enter the five-product replay. The other fits reused extracted candidates.

We then tested a different shape. We drew a quarter circle with a 12-pixel radius at a random angle in each healthy breakfast test photo. The network trained with straight strokes. All 102 curved edits per seed used identical pixels across methods and misses count as zero.

| Seed | Narrow hits | Wide hits with averaging | Narrow mean Dice (%) | Wide mean Dice (%) |
|---|---:|---:|---:|---:|
| 42 | 50 | 86 | 38.00 | 63.91 |
| 7 | 58 | 81 | 46.33 | 63.22 |
| 11 | 53 | 87 | 42.25 | 66.52 |
| 23 | 49 | 80 | 38.98 | 62.66 |

Run `python -m normal_parts.material_marks_check "${roots[@]}"` for the default report and add `--arcs` for the curve check. Use `--without-wide-marks` with that command or the live composition audit for the previous 12-candidate fallback. The simulations use familiar images. The healthy false alarm informed the design, so these checks are retrospective.

Among the remaining real misses, structural 049, 052, 069 and 074 first had a center inside the annotation at ranks 13, 19, 15 and 21 respectively. All four fallback networks gave negative scores to every correctly centered patch on those four photos. Structural 055, 061, 063 and 066 had no center inside their annotation among the first 24. This separates two failure modes. More proposals alone cannot explain the missed defects that already reached the classifier. Testing synthetic changes that better represent surface cuts is a priority.

| Simulated coverage at seeds 42 / 7 | Narrow | Wide with averaging |
|---|---:|---:|
| Aligned hits out of 62 | 47 / 47 | 60 / 60 |
| Perpendicular hits out of 62 | 48 / 49 | 61 / 61 |
| Random pairs touching both out of 102 | 28 / 26 | 74 / 64 |
| Random triples touching all three out of 102 | 23 / 23 | 39 / 41 |

Extra real proposals on 031 at both seeds and 021 at seed 7 already had prior warnings. On 021 the new outline covered 431 of 499 true pixels with 445 predicted, whereas the existing prediction covered all 499 with 1,431 predicted. This is a potential refinement opportunity, though other proposals on already flagged photos have poor coverage. We kept the existing priority rule.

Only breakfast boxes qualified. Fresh fits on previously empty breakfast inputs matched both incremental replays. All 15 pooled thresholds held with zero alarms on 575 healthy photos. The 973 / 972 overlapping defective images and final benchmark counts are unchanged. Other stages reuse archived measurements.

## Refining the outline of a reflective insert

Four missed surface cuts had a candidate in the correct region but received low scores. An exploratory classifier trained on curved synthetic shadows with a bright edge failed to separate those cuts from healthy seams at seeds 42 and 7. Tripling the field of view also failed and one healthy score exceeded the calibration maximum. Neither variant was deployed.

A separate error was visible on breakfast structural 021. The edge detector covered the entire insert but included a large area of surrounding packaging. We retained its learned material selection and used healthy training pixels to count combinations of maximum channel intensity and channel spread. In a 15 × 15 neighborhood, the largest number of unseen combinations on healthy validation images was 18. We consider trimming only above that limit and only inside a new edge warning. Previously accepted masks bypass the check.

We smooth log frequencies, split high and low frequencies within the warning using Otsu's method, then keep low-frequency components containing unseen pixels. A control on exact synthetic outlines exposed a failure. Trimming every eligible mask reduced their mean Dice from 100% to 89.29%. We now generate grayscale inserts of varying size, orientation and brightness on normal training photos, with known exact outlines. The smallest fraction retained by trimming a changed exact outline was 60.66%. We preserve the original unless the proposed fraction falls below that reference. With no calibration examples we leave the warning alone.

Four additional standalone edge proposals on 014, 046, 048 and 070 would have lost substantial real damage. Earlier stages already supplied masks on those photos. To protect the individual detector we require higher brightness variation inside the proposed reflective insert than in the material being removed. This comparison and the neighborhood scale are engineered. Test inspection influenced these choices.

| Structural 021 at seeds 42 / 7 | Before | After |
|---|---:|---:|
| Correct pixels out of 499 | 499 / 499 | 444 / 446 |
| Predicted pixels | 1,341 / 1,431 | 466 / 469 |
| Incorrectly included pixels | 842 / 932 | 22 / 23 |
| Dice (%) | 54.24 / 51.71 | 92.02 / 92.15 |

| Mean Dice on 62 synthetic validation edits (%) | Starting outline | Unrestricted trim | Final decision |
|---|---:|---:|---:|
| Exact | 100.00 | 89.29 | 100.00 |
| Expanded by six pixels per side | 57.52 | 95.25 | 92.32 |

The final decision improved 57 expanded outlines and preserved the other five. These controls supply a starting outline deliberately. They measure refinement independently from detection.

| Incremental measurement at seeds 42 / 7 | Before | After |
|---|---:|---:|
| Breakfast structural mean Dice (%) | 64.78 / 64.03 | 65.20 / 64.48 |
| Breakfast structural pooled Dice (%) | 89.21 / 89.24 | 89.24 / 89.26 |
| Five-product structural mean Dice (%) | 74.41 / 74.27 | 74.50 / 74.36 |
| Five-product structural pooled Dice (%) | 88.47 / 88.48 | 88.48 / 88.49 |

The archived comparison used fresh edge fits, then reapplied the final decision to every changed candidate. A separate scan checked all breakfast photos above the healthy color density limit. Only breakfast boxes qualified, and only 021 changed at each seed. The five-product replay reused earlier measurements for other stages. All 15 pooled thresholds passed, with 973 / 972 of 993 defective photos overlapping and all 575 healthy photos clear. The gain comes from one retrospective case and includes a loss of 55 / 53 true pixels.

Run `python -m normal_parts.surface_palette_check "${roots[@]}"` to fit the edge detectors and measure the final decision. The control means follow the column order above. Use `--without-surface-palette` in the live composition audit for the previous behavior.

## Learning the outline from the surrounding material

The shading detector included 910 / 1,104 healthy pixels around a thin insert on breakfast structural 031 at seeds 42 / 7. Color varied much less just outside its prediction. We trained a small network to compare each pixel and its neighbors with that outer band. On healthy training patches we drew 1,024 plain and 1,024 reflective inserts, expanded the masks and taught the network which pixels to keep. Both seeds use the same synthetic bank. The inserted shapes, feature scales and choice of experiment were informed by retrospective inspection.

Only new shading warnings qualify. We require more variation relative to the surrounding band than on all sampled unedited patches. Training on expanded masks alone could shrink correct reflective outlines. We therefore also learn a threshold on the median contrast along the inner boundary that minimizes balanced error between exact and expanded synthetic outlines. Empty outputs fall back to the original.

We generated 248 edits of each kind on healthy validation images. The table includes only cases above the variation threshold. The simple baseline keeps pixels more than two units of background variation from the mean. All methods start with the supplied outline.

| Mean Dice (%) at seeds 42 / 7 | Cases | Starting | Simple | Learned |
|---|---:|---:|---:|---:|
| Expanded plain | 32 | 52.95 | 90.52 | 94.36 / 94.23 |
| Expanded reflective | 43 | 60.21 | 90.07 | 91.98 / 91.98 |
| Exact plain | 1 | 100 | 100 | 100 / 100 |
| Exact reflective | 54 | 100 | 92.01 | 99.25 / 99.24 |

One exact reflective outline worsened at each seed. The simple baseline scored better on 031 itself (93.09 / 92.62). We chose the network for better synthetic performance. A standalone proposal on 072 at seed 7 would lose 398 true pixels. An earlier detector already owns that prediction and the final output stays unchanged.

| Incremental comparison at seeds 42 / 7 | Before | After |
|---|---:|---:|
| Structural 031 correct pixels out of 675 | 673 / 675 | 516 / 523 |
| Structural 031 predicted pixels | 1,583 / 1,779 | 520 / 528 |
| Structural 031 Dice (%) | 59.61 / 55.01 | 86.36 / 86.95 |
| Breakfast structural mean Dice (%) | 65.20 / 64.48 | 65.49 / 64.83 |
| Five-product structural mean Dice (%) | 74.50 / 74.36 | 74.56 / 74.44 |

Only breakfast qualified across five collections. We used freshly fitted shading proposals from all 275 breakfast test photos and replayed the other stages from archived measurements. Only 031 changed in the final predictions. All 15 pooled thresholds held with 973 / 972 of 993 defective photos overlapping and no alarms on 575 healthy photos. This corrects one outline and recovers no missed photos.

Run `python -m normal_parts.surface_border_check "${roots[@]}"` to rebuild the comparison. Use `--without-border-refinement` in the live composition audit for the previous behavior.

## Can a neural inventory survive changes in exposure?

The moving inventory used to stop if a thresholded shape count agreed on fewer than 60% of the first 64 normal photos. Multiplying each grayscale training and validation photo by a random gain between 0.70 and 1.30 exposed a problem. The counter still proposed four components on screw bags but only 35 of 64 images agreed. The old rule discarded the proposal before the network saw it.

We removed this cutoff from the live compact inventory. A convolutional detector now has to separate the last expected component from the strongest extra response. We require its training threshold to sit between the 95th percentile of extra responses and the 5th percentile of last expected responses on healthy validation images. The existing neural type classifier also checks inventory consistency.

We compared correcting exposure with leaving the original proposal alone. Independently repeating discovery after correction selected just two objects in both stress tests. Keeping the original count and rescaling a radius of seven to six gave only 55 / 53 correct totals on 60 validation photos at 30% gain variation. We now compare a native-resolution candidate when the classifier's radius of six lies in the discovered size range. This candidate matches the median brightness to the training reference and learns the intensity cutoff with the most consistent count. It must beat the original agreement. This preprocessing choice and the size range are engineered. The network decides whether the resulting detections support an inventory.

| Healthy screw bags at seeds 42 / 7 | ±30% gain | ±35% gain |
|---|---:|---:|
| Initial count agreement out of 64 | 35 | 34 |
| Corrected count agreement out of 64 | 45 | 47 |
| Neural count on validation out of 60 | 59 / 59 | 59 / 59 |
| Raw shape count on healthy test out of 122 | 61 | 62 |
| Corrected shape count on healthy test out of 122 | 89 | 90 |
| Neural count on healthy test out of 122 | 121 / 120 | 121 / 120 |
| Neural count and type totals on healthy test out of 122 | 117 / 119 | 118 / 117 |

The learned inventory was two components of each of two types. The test perturbations use a separate random stream. The totals compare predictions with the learned normal inventory. They do not measure center accuracy or defect localization. This stress test changes grayscale intensity after downsampling. It uses previously studied products and the two strengths share the same random draws.

On unmodified photos both seeds kept the original screw-bag view and rejected the other four inventories after neural calibration. The input to the accepted detector and its thresholds stayed the same. No Dice gain is claimed. Training the rejected candidates adds computation. The separate angular damage check still uses its original eligibility rule.

Run `python -m normal_parts.mobile_selection_check "${roots[@]}"` for the five original collections. Repeat with `--gain 0.30 "${roots[2]}"` and `--gain 0.35 "${roots[2]}"` in place of the five roots for the stress tests.

## When the lighting changes after training

We fitted the compact inventory on ordinary healthy photos. Multiplying each test image by a random factor from 0.70 to 1.30 and clipping to eight bits caused large false warnings. At seeds 42 / 7 this stage alone flagged 8 / 9 of 122 healthy bags, up from 0 / 1. The perturbation is applied to the color image at the detector input. Training and validation use the original lighting.

We learned a brightness reference for each cell of a 24 × 24 grid from normal training images. The first attempt concentrated nearly all the weight on one cell. The revised fit randomly hides about 90% of the grid, uses a penalty against concentrated weights and trains on artificial exposure changes applied before computing cell averages. The objective is to recover the known multiplier. At inference we use the weighted median of brightness ratios. A correction requires a shift beyond twice the largest healthy calibration deviation, agreement on direction across four quarters and a multiplier within the simulated training range. These safeguards are engineered. The method cannot restore detail lost to clipping.

| Mean absolute multiplier error × 100 at seeds 42 / 7 | Uncorrected | Uniform with safeguards | Learned with safeguards | Original images changed |
|---|---:|---:|---:|---:|
| Juice bottle | 14.72 | 12.52 | 5.15 / 5.06 | 0 / 0 |
| Breakfast box | 15.03 | 4.29 | 11.57 / 11.47 | 0 / 0 |
| Screw bag | 14.69 | 7.71 | 3.32 / 3.35 | 0 / 0 |
| Pushpins | 14.74 | 4.88 | 5.75 / 5.66 | 3 / 6 |
| Splicing connectors | 14.74 | 10.04 | 7.64 / 6.21 | 0 / 0 |

All 1,568 original photos and their altered copies were checked. The learned estimate before safeguards improved on uniform weighting for breakfast boxes (1.45 / 1.39 versus 2.53), but the conservative calibration blocked many helpful corrections. The affected original photos were structurally defective pushpin trays.

### Compact inventory in isolation

| Screw bags at seeds 42 / 7 | Original | Shifted | Uniform correction | Learned correction |
|---|---:|---:|---:|---:|
| Logical pooled Dice (%) | 59.91 / 64.60 | 56.67 / 56.38 | 59.25 / 62.22 | 59.87 / 63.41 |
| Combined pooled Dice (%) | 55.68 / 60.82 | 52.32 / 51.13 | 56.26 / 57.13 | 56.27 / 59.17 |
| Mean combined Dice per defective photo (%) | 17.83 / 18.64 | 19.13 / 18.51 | 18.47 / 18.21 | 18.68 / 18.44 |
| Defective photos with overlap out of 219 | 59 / 61 | 70 / 75 | 61 / 65 | 61 / 61 |
| Healthy warnings | 0 / 1 | 8 / 9 | 2 / 1 | 1 / 1 |
| Photos with changed pixel counts versus original | 0 / 0 | 38 / 42 | 16 / 16 | 12 / 11 |

The learned correction improved pooled logical Dice and reduced false alarms, but lost some overlap. Of the 13 / 17 cases losing overlap, 10 / 13 had previously triggered a broad 110,148-pixel warning. Some covered large real defects. Logical pixel precision rose from 68.45 / 62.73 to 87.93 / 88.08 percent, while recall fell from 48.35 / 51.20 to 45.39 / 49.54 percent. This isolated stage omits the other detectors and their later reviews. It cannot establish an improvement for the complete pipeline.

Keep lighting correction experimental with `fit_scenes(roots, seed, lighting=True)`. The default remains off. Run `python -m normal_parts.scene_lighting_check "${roots[@]}"` for the first table, or `python -m normal_parts.scene_lighting_check --inventory "${roots[2]}"` for the second. Use `--full --seed 42` with all five roots for the full model comparison. Each metric array reports pooled Dice, mean Dice, overlapping photos and healthy warnings. Gain errors list the initial error, uniform and learned estimates, then both estimates after safeguards.

## Choosing a brightness reference from healthy examples

The learned lighting model changed 3 / 6 unaltered pushpin images at seeds 42 / 7. These structural photos were already brighter across much of the frame. The median estimated brightness also moved between healthy training and validation images. In a separate experiment, comparing intensity percentiles suppressed the six changes in one run but rejected useful corrections on screw bags. Selecting the best of those percentile checks by simulated validation error changed 17 unaltered tray photos. We dropped the percentile check.

The adaptive option increases each candidate's correction threshold by the absolute difference between its median training and validation estimates. It tries both learned spatial weights and equal weights on the same simulated changes to healthy validation photos. It keeps the lower mean absolute error, preferring learned weights on ties. Neither product names nor defect annotations enter the choice. This is a calibrated choice between two engineered options.

| Mean absolute multiplier error × 100 at seeds 42 / 7 | Earlier learned | Adaptive | Selected weights |
|---|---:|---:|---|
| Juice bottle | 5.15 / 5.06 | 5.36 / 5.20 | Learned |
| Breakfast box | 11.57 / 11.47 | 4.77 / 4.77 | Equal |
| Screw bag | 3.32 / 3.35 | 3.43 / 3.43 | Learned |
| Pushpins | 5.75 / 5.66 | 5.20 / 5.20 | Equal |
| Splicing connectors | 7.64 / 6.21 | 8.59 / 7.23 | Learned |
| All 1,568 photos | 6.49 / 6.16 | 5.45 / 5.14 | |

No unaltered input was changed by the adaptive option at either seed. The aggregate improvement mainly comes from breakfast boxes. On a second draw of brightness changes the aggregate error fell from 6.44 / 6.18 to 5.53 / 5.14. Both draws reuse the same underlying benchmark photographs. We checked both using in-memory image features, including separately altered copies for the two draws.

### Compact inventory on the second draw

| Screw bags at seeds 42 / 7 | Shifted | Earlier learned | Adaptive |
|---|---:|---:|---:|
| Logical pooled Dice (%) | 51.38 / 56.09 | 59.88 / 64.60 | 59.88 / 64.60 |
| Combined pooled Dice (%) | 45.83 / 50.00 | 55.18 / 60.31 | 55.18 / 60.32 |
| Overlap out of 219 defective photos | 61 / 74 | 61 / 62 | 61 / 61 |
| Warnings out of 122 healthy photos | 8 / 8 | 1 / 1 | 1 / 1 |

The first draw gave identical inventory overlap counts to the earlier lighting correction. On the second draw the only difference between corrections was structural 061 at seed 7. The earlier warning overlapped 40 of 11,782 annotated pixels and predicted 1,077 pixels. The adaptive option returned an empty mask. Improved brightness estimation does not establish a gain in full detector localization.

Use `fit_scenes(roots, seed, lighting="adaptive")` to opt in. Boolean true retains the earlier learned correction and false remains the default. Run `python -m normal_parts.scene_lighting_check "${roots[@]}"` for the first draw. Add `--gain-seed 3724` for the second draw or use `--inventory "${roots[2]}"` in place of the five roots for the isolated inventory comparison. The sixth error entry is the adaptive result.

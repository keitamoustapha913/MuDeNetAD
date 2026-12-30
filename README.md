# MuDeNetAD

[Five-product progress in plain language](FIVE_PRODUCT_PROGRESS.md)

[Recognizing bent and shortened components](AXIAL_DETAIL.md) and [checking unfamiliar colors](COLOR_DISTANCE.md) improve localization across the five-product benchmark.

[Learning to find missing fragments](PARTIAL_ERASURE.md) recovers nine additional damaged pushpin trays per run.

[Recognizing normal parts in overfilled compartments](RECOLORED_PARTS.md) reduces excess marking on pushpins.

[Correcting an oversized warning](STABLE_DETAIL.md) explains why filling empty predictions alone cannot meet all five structural targets.

[Scratch detection experiments](FINE_SURFACE.md) compare additional defects found with false alarms on good products.

[Variant-specific normal references](VARIANT_RESIDUAL.md) bring all five shared logical and combined Dice scores above 80% in the retrospective evaluation.

[Learning component orientation](ROLE_ROTATION.md) tests whether rotating an unfamiliar patch restores a normal match.

[Color and contrast checks](PATCH_BALANCE.md) examine false alarms and defect boundaries across all five products.

[Experimental patch model](PATCH_COMPATIBILITY.md) compares missed defects and false alarms across all five products.

[Shared detector results](MATERIAL_EXCHANGE.md) cover all five products and explain the breakfast-box improvement.

[Standalone five-product evaluation](SHARED_COMPOSITION.md) compares learned logical checks with a neural damage detector.

[Checking damaged components](SEPARATE_BODY.md) explains how a visible body can rule out a missing part.

This project is managed with [uv](https://docs.astral.sh/uv/). Use `uv` to
create/synchronize the environment and run project commands.

## Setup

```bash
uv sync
```

## Smoke test

```bash
uv run python train_mudenet_logical.py \
  --smoke-test \
  --teacher-arch MuDeNetReplicate
```

## Train the logical module

```bash
uv run python train_mudenet_logical.py \
  --data-root /data/mvtec_loco/breakfast_box/train/good \
  --teacher-checkpoint /models/mudenet_teacher.pt \
  --teacher-arch MuDeNetReplicate \
  --teacher-format state_dict \
  --output-dir runs/breakfast_box_logical
```

Select `ResNet-18` to use `FrozenMuDeNetTeacher`, or `MuDeNetReplicate` to use
`LightweightMuDeNetTeacherReplication`.

`ResNet-18V2` uses native `80x80`, `40x40`, and `20x20` teacher stages. Its
R2V5 outputs use contextual residual heads:

```text
R2 stage feature
    -> feature + zero-initialized 3x3 correction
    -> dense 1x1 output projection
    -> R2 stage output
```

After normal joint training, V2 runs 50 clean, mean-only terminal epochs by
default. During this terminal phase A and the R2 encoder are frozen; only the
three contextual heads update. The original `best.pt` remains unchanged, and
the inference-oriented result is written to `best_contextual_heads.pt`. Change
the duration with `--r2-head-calibration-epochs N`, or set it to `0` to disable
the terminal phase.

The V4 autoencoder decoder uses dense transpose convolutions at every spatial
stage. In particular, its 64x64 and 128x128 stages use `groups=1`, allowing
every output channel to combine every input channel.

Training uses a weighted, mutually exclusive non-dilutable reconstruction loss
for both `A -> T` and `R2 -> A`. At each feature level, locations are assigned
in this order: global worst, per-image worst, top 5% of still-unassigned
locations, then the mean of all remaining locations:

```text
loss = 1.00 * mean
     + 0.05 * global worst
     + 0.25 * top-k worst
     + 0.05 * per-image worst
```

Each spatial location contributes to at most one enabled term, preventing the
same worst pixel from being counted repeatedly. A disabled term reserves no
locations, so setting all hard weights to zero produces the ordinary full-map
mean. Change the hard-location fraction with
`--loss-topk-fraction`; for example, `--loss-topk-fraction 0.01` uses the worst
1%. The four coefficients are configurable with `--loss-mean-weight`,
`--loss-global-worst-weight`, `--loss-topk-weight`, and
`--loss-per-group-worst-weight`.

When resuming a compatible legacy V4 checkpoint, grouped decoder kernels are
expanded block-diagonally into dense kernels. Because both the architecture and
loss semantics changed, Adam state, AMP scaler state and the old incomparable
best metric are reset automatically. Native dense checkpoints preserve their
optimizer state. Inference applies the same grouped-to-dense weight migration
without changing the represented legacy connections.

When validation is enabled, every tenth validation epoch saves a color heat map
and denormalized-image overlay under `output-dir/heat_maps/` by default. Use
`--vis-every N` to change the interval, and `--vis-every 0` to disable it. The
same first held-out validation image is used at every visualization epoch.
All held-out validation images are still processed when calculating validation
loss and selecting `best.pt`; selecting one fixed image affects only the saved
PNG and overlay. This provides a common visual progress reference without
writing a plot for every validation image.

At every visualization interval, the current A and R2 networks run over the
normal training split again without augmentation. Their raw logical maps are
used to calculate a spatial population mean and standard deviation, each with
shape `[1, 1, image_size, image_size]`. The held-out validation map is then
standardized with that normal-training ruler:

```text
z = (raw_map - normal_mean) / (normal_std + epsilon)
```

Only positive z-scores are displayed. Every epoch and image uses the same fixed
display range `[0, 6]` by default, so a weak normal response is no longer made
artificially hot by per-image min-max normalization. Change the fixed ceiling
with `--visualization-z-max`; for example:

```bash
uv run python train_mudenet_logical.py \
  --teacher-arch ResNet-18 \
  --data-root "$HOME/Downloads/juice_bottle_dataset_AD" \
  --output-dir runs/mudenet_calibrated \
  --vis-every 10 \
  --visualization-z-max 6
```

Each visualization also writes `epoch_XXX_calibration.json` with the normal
population count, summary statistics, fixed validation-image identity and
display range. Validation losses and checkpoint selection remain independent
of this display calculation.

After training, matching spatial mean/std tensors are attached to both
`best.pt` and `last.pt`. This final calibration always uses each checkpoint's
own A/R2 weights, even when its epoch is not a visualization interval.

## Slot Attention two-view objective

V76 trains Slot Attention with two views of each normal image. One random
spatial transform is shared by both views; the second view adds only a small
photometric change. This keeps Slot Attention mask coordinates aligned for
cross-view mask comparison.

The slot objective combines feature prediction with object-slot diversity,
mask-overlap, combined-area consistency, Hungarian-matched slot and mask
consistency, weak mask smoothness, and a minimum-mass dead-slot penalty. The
individual terms are written to `metrics.csv` as `train_slot_*` and
`validation_slot_*` columns. The defaults are conservative; all weights and
the minimum mass are explicit `--slot-*` training arguments. Do not use
independent rotations, flips, or crops for the two views unless the second
mask is transformed back into the first view's coordinates before comparison.

## Inference

Run inference with a calibrated `best.pt` or `last.pt` checkpoint. For a V2
run with terminal contextual-head calibration, use `best_contextual_heads.pt`.
The command
saves one color PNG heat map, one image overlay, aggregate raw scores, and
standardized `z_*` scores in `scores.csv` per input image. All inputs use the
same checkpoint-owned spatial mean/std and fixed z-score display range.
Uncalibrated checkpoints are rejected rather than silently reverting to
per-image normalization.

```bash
uv run python inference_mudenet_logical.py \
  --checkpoint runs/mudenet_logical/best.pt \
  --input /data/mvtec_loco/breakfast_box/test \
  --output-dir runs/mudenet_logical_inference
```

Before calculating localization metrics, export the test masks into a sibling
`ground_truth` directory:

```bash
uv run python scripts/export_juice_bottle_ground_truth_masks.py \
  --test "$HOME/Downloads/juice_bottle_dataset_AD/test" \
  --ground-truth "$HOME/Downloads/juice_bottle/ground_truth" \
  --output "$HOME/Downloads/juice_bottle_dataset_AD/ground_truth"
```

Add `--calculate-metrics-report` to print and save both image-level and
localization metrics. When `--input` is the `test` directory, inference finds
the exported masks in the sibling `ground_truth` directory automatically:

```bash
uv run python inference_mudenet_logical.py \
  --checkpoint runs/mudenet_logical/best_contextual_heads.pt \
  --input "$HOME/Downloads/juice_bottle_dataset_AD/test" \
  --output-dir runs/mudenet_logical_inference \
  --calculate-metrics-report
```

Use `--ground-truth-dir /path/to/exported/ground_truth` when the masks are not
the sibling of the input directory.

Metric labels come from each image's immediate parent directory:

```text
test/
├── good/                    negative class for both reports
├── logical_anomalies/       positive class for logical AUROC
└── structural_anomalies/    positive class for structural AUROC
```

The two anomaly categories are evaluated independently against `good`. Images
in other folders are ignored. All three required folders must contain at least
one image. The machine-readable result is saved as `metrics_report.json` next
to `scores.csv`. The report also includes the per-class average raw mean,
maximum and P95 image scores under `class_score_means`; these values are raw
feature-disagreement magnitudes, not probabilities.

The report's primary localization result is
`yellow_to_red_visual_overlap`. It applies the same checkpoint z-score
normalization used by the saved PNG and classifies normalized display values
greater than or equal to `0.625` as anomalous. In the jet color map, `0.625` is
yellow and larger values progress through orange to red. The report compares
that binary prediction with the exported mask using:

- precision: how much of the yellow/red prediction is inside ground truth;
- recall: how much ground truth is covered by yellow/red pixels;
- Dice and IoU: overall predicted-versus-ground-truth overlap.

Both pooled and macro-per-image values are included. Anomaly images are also
reported by the number of source masks merged for that image. This prevents a
large one-mask group from hiding failures on two-mask logical arrangements.
Per-image values are available under `per_image`.

Continuous ranking metrics remain separate under `display_ranking`:

- `pixel_auroc` and `pixel_average_precision` rank the visible display scores;
- `aupro_0_30_fpr` measures connected-region overlap up to 30% background FPR.

`raw_ranking_diagnostic` retains equivalent metrics for the unnormalized raw
map, but those values do not describe yellow/red visualization overlap.

Exported grayscale values greater than zero are ground-truth foreground.
Binary visual overlap is evaluated at the saved 640×640 display resolution.
Continuous display and raw ranking metrics use the native fused map resolution
(80×80 for ResNet-18V2) to avoid treating interpolated display pixels as new
evidence. AUPRO uses 8-connected regions. Ground-truth masks are used only
after inference for evaluation; they are never passed to A or R2.

## Juice bottle component experiment

See [component relationships in juice bottles](BOTTLE_RESEARCH.md) for a
CPU-only detector, the icon–liquid ablation, split limitations, evaluation
commands and single-image inference. This experiment runs independently
of the V76 checkpoint pipeline.

## Learned normal components

[Learned compartment boundaries](COMPOSITION.md#discovering-compartments-from-quantities-that-stay-constant) raised pooled pushpin logical Dice to 93.49% and 93.51% at seeds 42 and 7. [Ingredient substitutions](COMPOSITION.md#distinguishing-ingredient-substitutions-from-local-changes) recovered the last missed logical breakfast-box image in this pipeline at both seeds. [Comparing neighborhoods within each learned region](COMPOSITION.md#localizing-unfamiliar-material-within-a-learned-compartment) raised mean breakfast-box structural Dice to 51.42% and 48.28%. The detector still missed 22 and 28 of the 90 structural defects.

[Learning which way a component extends](COMPOSITION.md#learning-which-way-a-component-extends) recovered all previously missed logical screw-bag defects at both seeds. Mean logical Dice rose to 88.27% and 88.05%, with unchanged structural predictions.

[Learning to distinguish a lasting offset from a wobble](COMPOSITION.md#learning-to-distinguish-a-lasting-offset-from-a-wobble) recovered the remaining missed connector case. All 561 logical defects had some overlap at both seeds. Structural misses remained at 49 and 58 of 432.

[Checking surface damage at multiple scales](COMPOSITION.md#checking-surface-damage-at-multiple-scales) recovered three connector defects per seed and one screw-bag defect at seed 7. Structural misses fell to 46 and 54 of 432. Breakfast boxes remained the largest source of misses.

[Learning how dark marks vary by component type](COMPOSITION.md#learning-how-dark-marks-vary-by-component-type) raised mean structural Dice on breakfast boxes to 52.94% and 49.17%. The detector still missed 20 and 27 of 90 structural cases there.

[Learning how far a small defect extends](COMPOSITION.md#learning-how-far-a-small-defect-extends) raised mean structural Dice on breakfast boxes to 53.76% and 49.83%. Existing false alarms grew slightly.

[Predicting a hidden pixel from its surroundings](COMPOSITION.md#predicting-a-hidden-pixel-from-its-surroundings) recovered one tray crack at both seeds. Structural misses fell to 43 and 52 out of 432, with no additional alarms on good images.

[Learning when neighboring materials share space](COMPOSITION.md#learning-when-neighboring-materials-share-space) improved four underfilled breakfast boxes. Mean logical Dice rose to 85.26% and 85.48% across all 83 logical cases.

[Counting texture outside a visible component](COMPOSITION.md#counting-texture-outside-a-visible-component) recovered a missed screw shortage at seed 7. Pooled screw-bag logical Dice rose from 95.99% to 96.98%, with unchanged structural masks.

[Stabilizing the learned movement area](COMPOSITION.md#stabilizing-the-learned-movement-area-and-shortage-counts) narrowed the range of logical shortage detections from 3–12 to 11–12 over eight screw-bag fits. The two full benchmark seeds retained their prior predictions.

[Distinguishing broken and missing connections](COMPOSITION.md#distinguishing-broken-and-missing-connections) raised mean connector logical Dice from 84.64% to 85.18% and from 83.70% to 84.46%. A simple quartile rule matched the neural classifier on these cases.

[Learning where edges usually appear](COMPOSITION.md#learning-where-edges-usually-appear) reduced breakfast-box structural misses from 19 to 17 and from 26 to 23 without adding clean-image alarms.

[Comparing dark spots with their surroundings](COMPOSITION.md#comparing-dark-spots-with-their-surroundings) recovered three more breakfast-box defects at seed 7. Mean structural Dice rose from 52.41% to 53.98%. Seed 42 retained its previous masks.

[Learning both ends of a displaced join](COMPOSITION.md#learning-both-ends-of-a-displaced-join) improved mean connector logical Dice from 85.18% to 85.40% and from 84.46% to 85.08%. The changes affected four small defects at each seed.

[Calibrating small mask expansions](COMPOSITION.md#calibrating-small-mask-expansions) raised mean structural Dice on pushpins from 80.87% to 81.10% and from 80.84% to 81.13%. Logical and clean predictions stayed unchanged in the replay.

[Tracing a curved cut](COMPOSITION.md#tracing-a-curved-cut) recovered the same previously missed breakfast-box defect at both seeds. Mean structural Dice rose from 55.61% to 56.10% and from 53.98% to 54.46%.

[Predicting internal contacts](COMPOSITION.md#predicting-internal-contacts) reduced connector structural misses from 16 to 9 and from 17 to 9, using only normal images for training. Other initializations produced additional clean alarms.

[Checking confidence at both endpoints](CONTACT_STABILITY.md) preserved both primary runs. Across four additional enabled refits, it removed four false alarms at the cost of eight fewer recoveries.

[Learning contact confidence](CONTACT_STABILITY.md#learning-confidence-from-normal-responses) raised average per-image structural Dice from 62.33% to 63.51% across five new enabled refits, with two extra clean alarms. Both primary runs were unchanged.

[Finding transparent strips on learned components](LANDMARK_BANDS.md) reduced breakfast-box structural misses from 16 to 15 and from 19 to 17. Logical and clean predictions stayed unchanged in the replay.

[Correcting a misplaced center](LANDMARK_BANDS.md#learning-to-correct-a-misplaced-center) raised mean structural Dice on breakfast boxes from 57.04% to 57.69% at seed 42. Seed 7 was unchanged. The separate learned confidence rule increased false detections on simulated compact patches and remains experimental.

[Transferring a landmark correction network](SHARED_OFFSET.md) reduced center errors on all five products at both seeds, including when each target was excluded from correction training. Each product still provided normal reference images.

[Predicting a missing component from visible parts](SHARED_COMPLETION.md) tests one attention network across five products. The experimental correction improved mean logical Dice on breakfast boxes by 0.06 and 0.03 percentage points. The existing slot model remained stronger on some products.

[Estimating which position is empty](SHARED_COMPLETION.md#when-visible-parts-compete-for-the-same-position) reduced hidden-position error at both seeds. A shared neural scorer transferred poorly to pushpins, and the previous fixed locations still gave better real pushpin masks.

[Selecting a single missing position](SHARED_COMPLETION.md#selecting-one-missing-position) recovered most of the lost pushpin accuracy when transferring the neural scorer from four other products. A simple occupancy rule matched the strongest-score readout.

[Checking unusual outlines outside component crops](CLOSED_EDGES.md) recovered one previously missed breakfast-box object at 95.82% Dice. Mean structural Dice increased by 1.06 percentage points at both seeds. The replay preserved all clean and logical predictions across five products.

[Learning which outline to select](CLOSED_EDGES.md#can-one-network-choose-the-outline) matched the full detector's existing pixel counts. Only 51 of 575 simulated defects gave the network multiple outlines to choose from.

[Predicting defect pixels directly](DENSE_PASTE.md) raised mean Dice on 575 simulated insertions from 6.44% to 35.26% and 37.85%. Neither calibrated variant recovered additional real defects in the full replay. The model remains experimental.

[Learning normal network responses by position](SPATIAL_RESPONSE.md) improved structural proposal Dice at both seeds. The joint decision still missed every defect that had an empty prediction in the full replay.

[Ranking multiple candidate regions](RESPONSE_CANDIDATES.md) improved the shared network’s calibrated structural Dice at both seeds. Even the best of ten candidates averaged under 10% Dice on previously empty structural cases.

[Learning mask boundaries](RESPONSE_DECODER.md) improved structural overlap on the same accepted images at both seeds. The shared classifier still failed on previously empty structural cases.

[Predicting hidden regions from distant context](DISTANT_PREDICTION.md) separates better logical image ranking from pixel localization. The exchange classifier improved image AUROC but lost point hits against linear prediction.

[Testing which region explains a mismatch](CONTEXT_REPAIR.md) shows that the repair signal improves image ranking, while a simpler network trained on exchanges produces better logical masks.

[Learning when to keep a logical mask](CONTEXT_POOL.md) improved mean logical Dice over peak alarms at both seeds. The largest gains came from pushpins and connectors, while freely moving inventories remain difficult.

[Learning inventory totals without coordinates](CELL_TOTALS.md) improved pushpin image ranking and mask selection. Synthetic removals transferred poorly to real screw bags.

[Finding missing dividers](NEIGHBOR_STRIP.md) explains how the detector can find a logical defect when all the expected parts are present.
[Learning two inventories](DUAL_INVENTORY.md) examines missing parts in freely moving groups.
[Checking a third candidate](RANK_SURPLUS.md) tests whether an apparent extra part belongs to a learned pair.
[Learning material regions](ADAPTIVE_ORIGIN.md) selects the region count from normal images and checks the contents of each region.
[Testing component relationships](CONTEXT_ROUTE.md) checks which landmarks predict the rest of the product.
[Reading a material level](NEURAL_CUT.md) checks the bottle fill boundary and label identities using normal examples.

[Resolving multiple parts in one position](PEAK_OVERFLOW.md) tests whether the detector can recover overlooked parts and trace visible duplicates.

[Learning the area of a missing component](SLOT_DENSITY.md) compares neural footprints with circles, ellipses and rectangles under identical alarm decisions.

[Testing brightness sensitivity](EXPOSURE.md) shows how changing illumination during training affected component matching and logical localization across five products.

[Matching each landmark to its surroundings](LANDMARK_CONTRAST.md) tests whether learned appearance relationships can localize defects missed by position and count checks.

[Testing whether other components predict a hidden role](RAY_CONTEXT.md) compares a learned choice between counting roles and checking positions with a simple position-first rule.

[Learning an inspection direction around each landmark](RAY_INVENTORY.md) improved screw-bag mean logical Dice over compact parts alone. The same two-role assumption produced frequent false alarms on pushpins.

Run `python -m normal_parts.closed_edges_results` from the repository root to reconstruct the current five-product results from archived counts. All 15 pooled targets passed at both seeds. This retrospective comparison combines verified earlier predictions with the new refinements. The detector still uses engineered decisions to select and combine learned models.

[Five-product evaluation with local depth and color confirmation](COMPOSITION.md#five-product-evaluation-with-local-depth-and-color-confirmation) met **all 15 pooled Dice targets** at seeds 42 and 7 across 1,568 test images per seed. Checking the packaging outline and color evidence raised screw-bag structural Dice from 83.594% to 85.281% and from 84.223% to 85.115%, respectively.

These retrospective results are sensitive to image selection. The detector missed 29 and 32 of 90 breakfast-box structural defects. The pipeline still uses manually designed rules for choosing strategies and combining evidence.

[Results](normal_parts_evidence_context_results.json) · [Image sensitivity](normal_parts_evidence_sensitivity.json) · [Predictor](normal_parts/evidence_context.py)

### Earlier component experiments

[Follow-up screw-bag experiments](COMPOSITION.md#combining-outline-and-attachment-recovery) raised structural Dice from 74.64% and 74.43% to 75.85% and 76.14% in fresh fits. A subsequent [patch comparison](COMPOSITION.md#comparing-local-appearance-at-two-scales) reached 76.54% and 76.98% by replaying whole-mask choices. Both remain below the 85% target. The five-product results below use the earlier predictor.

[Five-product replay](COMPOSITION.md#replaying-one-predictor-across-five-products) reproduced the archived overlap counts on all 1,568 images at each of two seeds. The shared predictor met 14 of 15 pooled Dice targets at each seed. Screw-bag structural Dice reached 74.64% and 74.43% against a target above 85%. A [separate attachment experiment](COMPOSITION.md#recovering-missing-attachments-in-screw-bags) recovered one and two additional defects respectively. [Replay results](normal_parts_component_replay_results.json)

[Checking the ends](COMPOSITION.md#checking-individual-ends-and-short-fragments), [excluding stationary boundaries](COMPOSITION.md#separating-stationary-boundaries-from-bent-extensions) and [aligning the surviving centerline](COMPOSITION.md#aligning-missing-material-to-the-surviving-centerline) raised pushpin structural Dice to 85.53% and 85.33% at seeds 42 and 7. Both runs had some overlap on every defect and no clean alarms. Mean structural Dice was 80.87% and 80.84%. The evaluation is retrospective. [End checks](normal_parts_terminal_completion_results.json) · [Background checks](normal_parts_axis_backdrop_results.json) · [Alignment results](normal_parts_axis_refinement_results.json)

[Completing partial foreign-object masks](COMPOSITION.md#completing-partial-foreign-object-masks) raised pushpin structural Dice to 81.98% and 81.88% at seeds 42 and 7. Both seeds changed 18 structural predictions, preserved the logical results and left all clean images unmarked. Four of 81 structural defects still had no overlap. [Per-image comparison](normal_parts_foreign_completion_results.json)

[Predicting missing and bent parts from the visible body](COMPOSITION.md#predicting-missing-and-bent-parts-from-the-visible-body) reduced pushpin structural misses from 45 to 4 out of 81 at both seeds. Pooled structural Dice reached 73.45% and 71.55%, below the 85% target. The neural direction correction added about half a point over a straight continuation. Logical predictions and clean results stayed unchanged. [Per-image comparison](normal_parts_axis_completion_results.json)

[Checking apparent vacancies and duplicates against normal shapes](COMPOSITION.md#checking-apparent-vacancies-and-duplicates-against-normal-shapes) raised pushpin structural Dice from 29.19% and 15.10% to 60.67% and 58.46% at seeds 42 and 7. Both runs retained overlap on all 91 logical defects and flagged none of the 138 clean images. Both missed 45 of 81 structural defects. [Per-image comparison](normal_parts_repeated_material_results.json)

[Discovering repeated sections within a support](COMPOSITION.md#discovering-repeated-sections-within-a-support) raised connector structural Dice to 86.25% and 86.35% at seeds 42 and 7. Both runs passed all three pooled targets. Mean structural Dice reached 56.29% and 55.26%, with 21 and 23 of 85 defects missed. Removing a single false alarm moved seed 7 above the structural threshold. [Per-image comparison](normal_parts_repeat_surface_results.json)

[Checking visible supports and loose material](COMPOSITION.md#separating-loose-material-from-a-patterned-backdrop) raised connector structural Dice to 78.66% and 75.82% at seeds 42 and 7. Mean structural Dice reached 48.65% and 47.54%, with 26 and 27 of 85 structural defects missed. The scan preserved all logical defect counts and removed one clean false alarm at seed 42. [Per-image comparison](normal_parts_path_backdrop_results.json)

[Following the appearance of a connection](COMPOSITION.md#following-the-appearance-of-a-connection) raised connector structural Dice to 70.96% and 74.71% at seeds 42 and 7. The scan missed 27 and 30 of 85 structural defects, down from 45 and 49. Logical and clean pixel counts stayed unchanged on every image. [Per-image comparison](normal_parts_path_scan_results.json)

[Learning support boundaries from landmarks](COMPOSITION.md#learning-surface-boundaries-from-nearby-landmarks) raised connector structural Dice from 11.38% and 16.69% to 62.50% and 66.10% at seeds 42 and 7. Logical Dice stayed at 94.04% and 94.09%. The scan still missed 45 and 49 of 85 structural defects. [Per-image comparison](normal_parts_surface_scan_results.json)

[Tracking moving surfaces](COMPOSITION.md#tracking-moving-surfaces-in-the-component-scan) raised juice-bottle structural Dice from 25.06% and 28.04% to 86.63% and 86.55% at seeds 42 and 7. Both runs passed all three pooled targets. Mean structural Dice was 73.30% and 73.21%. The system flagged 5 and 6 of 94 clean bottles. [Per-image comparison](normal_parts_variant_scan_results.json)

[Verifying object size](COMPOSITION.md#verifying-object-identity-and-size-in-breakfast-boxes), [calibrating patch scores by material](COMPOSITION.md#calibrating-unusual-patches-by-learned-material) and [checking the spaces between objects](COMPOSITION.md#checking-evidence-around-visible-objects) brought breakfast-box structural Dice to 86.38% and 86.59% at seeds 42 and 7. Both runs passed all three pooled targets on this category. Mean structural Dice was 46.53% and 45.40%, with 29 and 32 of 90 structural defects missed. [Per-image comparison](normal_parts_region_context_results.json)

[Checking for mixed materials](COMPOSITION.md#detecting-mixed-materials-in-learned-regions) and [finding surface damage](COMPOSITION.md#finding-surface-damage-in-learned-regions) raised breakfast-box combined Dice from 79.50% and 79.30% to 85.59% and 85.30% at seeds 42 and 7. Structural Dice reached 82.03% and 79.18%, below the 85% target. The detector missed 39 and 43 of 90 structural defects and flagged 7 and 5 of 102 clean boxes. [Contact results](normal_parts_region_contact_results.json) · [Surface results](normal_parts_region_damage_results.json)

[Checking surface damage before changing a length prediction](COMPOSITION.md#distinguishing-a-damaged-surface-from-a-length-violation) and [examining the edges of gaps](COMPOSITION.md#using-texture-around-a-predicted-gap) raised screw-bag structural Dice to 69.23% and 67.33% at seeds 42 and 7. Logical Dice stayed at 96.57% and 95.09%. The scan still missed 22 and 20 of 82 structural defects. [Per-image results](normal_parts_gap_texture_results.json)

[Refining component edges and learning faint insertions](COMPOSITION.md#recovering-faint-and-oversized-parts) raised screw-bag structural Dice to 74.64% and 74.43% at seeds 42 and 7. Edge alignment improved both runs. The wider scoring window recovered the same additional defect at both seeds. The 85% structural target remains open for this scan. [Per-image comparison](normal_parts_part_contrast_results.json)

[Learning normal texture](COMPOSITION.md#learning-which-texture-the-normal-parts-explain) and [checking individual parts](COMPOSITION.md#looking-for-damage-within-an-expected-part) reduced screw-bag structural misses from 43 and 42 to 25 and 24 at seeds 42 and 7. Structural Dice reached 65.51% and 61.52%, below the 85% goal. [Per-image results](normal_parts_compact_completion_results.json)

[Learning to recognize oversized parts](COMPOSITION.md#learning-to-segment-oversized-components) and [checking their shapes](COMPOSITION.md#verifying-size-predictions-against-learned-components) raised screw-bag structural Dice to 55.71% and 50.90%. The scan still missed 43 and 42 of 82 structural defects. [Per-image comparison](normal_parts_scale_match_results.json)

[Learning outlines and abnormal colors](COMPOSITION.md#reconstructing-missing-foreground-in-mobile-scenes) reduced structural misses from 79 to 47 of 82 screw bags at both seeds. Structural Dice reached 36.20% and 33.28% in this experimental scan. The [paired counts](normal_parts_mobile_repair_results.json) include all 341 images per seed.

[Five-product logical localization](COMPOSITION.md#running-the-learned-logical-checks-together) exceeded 80% pooled and mean per-image logical Dice for every product at both seeds. The logical scan missed 79 of 82 structural screw-bag defects at each seed. The [per-image counts](normal_parts_logical_scan_results.json) include both defect types and normal images.

[Learning a material boundary](COMPOSITION.md#learning-a-material-boundary-from-normal-variant-differences) and [recognizing exchanged labels](COMPOSITION.md#recognizing-labels-independently-of-location) raised experimental bottle logical Dice to 82.18% and 83.79%. The scan overlapped all 142 logical defects at each seed but also raised logical alarms on 24 of 94 structurally damaged bottles.

[Checking both sides of a learned relationship](COMPOSITION.md#checking-both-sides-of-a-single-learned-relationship) and [locating patterns inside visible components](COMPOSITION.md#locating-a-pattern-inside-a-visible-component) improved 37 logical bottle cases at each seed. The experimental scan reached 74.44% and 76.00% pooled logical Dice. The [archive](normal_parts_partial_context_results.json) compares the visibility and appearance checks.

[Finding small spills around visible components](COMPOSITION.md#finding-small-spills-around-visible-components) raised mean logical Dice per breakfast-box defect to 81.16% and 82.04%. The experimental scan overlapped 82 of 83 defects at each seed, with six additional logical alarms on structurally damaged boxes.

[Learning where patches belong](COMPOSITION.md#learning-where-patches-belong) raised breakfast-box logical Dice in the experimental landmark scan from 15.07% to 85.29% at seed 42 and from 15.45% to 85.64% at seed 7. The [per-image results](normal_parts_patch_origin_results.json) show four misses and 22 logical alarms on structurally damaged boxes per seed.

[Checking for a third moving part](COMPOSITION.md#checking-for-a-third-moving-part) raised mean logical Dice per screw-bag defect to 83.48% and 82.09% at seeds 42 and 7. The scan recovered nine missed cases per seed and added one false alarm on a damaged bag at seed 7. The [per-image counts](normal_parts_mobile_scan_results.json) include the single-direction comparison.

[Learning alignment and length](COMPOSITION.md#learning-alignment-and-length-from-mobile-landmarks) increased mean logical Dice per screw-bag defect from 41.49% to 75.95% at seed 42 and from 40.63% to 74.53% at seed 7. The [recount](normal_parts_mobile_scan_results.json) includes false alarms and separate results for smaller defects.

[Learning the mix of freely moving parts](COMPOSITION.md#learning-the-mix-of-freely-moving-parts-from-image-patches) raised screw-bag logical Dice to 95.22% and 93.69% in the experimental scan. Only 11 of 89 smaller logical defects had overlap. The [archive](normal_parts_mobile_scan_results.json) compares total counts, learned types and surplus masks.

[Learning to check a shortage of moving parts](COMPOSITION.md#learning-to-check-a-shortage-of-moving-parts) adds a screw-bag fallback to the experimental spatial scan. It avoided shortage alarms on normal and damaged bags at both seeds but covered just 12 and 11 of 137 logical defects. The [controls](normal_parts_mobile_scan_results.json) show the cost of stricter calibration.

[Learning where a missing connection could run](COMPOSITION.md#learning-where-a-missing-connection-could-run) raised connector logical Dice to 83.55% at both seeds after excluding whole-frame annotations. A grayscale texture check removed three false logical alarms per seed. The [per-image archive](normal_parts_linked_scan_results.json.xz) includes straight interpolation and shuffled training controls.

[Predicting a missing attachment](COMPOSITION.md#predicting-the-missing-attachment-from-the-visible-one) raised mean logical Dice on connectors to 81.90% and 81.42%. Excluding whole-frame annotations, both means remain below 80%. The [per-image counts](normal_parts_linked_scan_results.json.xz) include constant and shuffled-pair controls.

[Finding gaps in noisy material profiles](COMPOSITION.md#finding-gaps-in-noisy-material-profiles) improved mean logical Dice on connectors at both seeds. The experimental scan still missed one defect at seed 42 and raised more logical alarms on structural defects.

The [five-product benchmark](COMPOSITION.md#five-products-with-all-four-updates) tests the four updates together and reports per-image limitations. The [hidden-part experiment](COMPOSITION.md#combining-predictions-of-a-missing-part) tests whether combining predictions helps after camera shifts.
The [translucent strip experiment](COMPOSITION.md#finding-a-translucent-strip-across-a-component) measures how a learned foreground mask changes localization on breakfast boxes.
The [faint strip experiment](COMPOSITION.md#learning-to-recognize-faint-surface-bands) replaces the fixed edge cutoff with three learned classifiers and evaluates their agreement.
The [camera alignment experiment](COMPOSITION.md#learning-where-the-camera-frame-belongs) tests a learned spatial model across all five products and measures the effect on missing-part masks.
The [component compatibility experiment](COMPOSITION.md#learning-which-parts-match-their-surroundings) tests whether parts that look normal individually belong together, without specifying the number of product variants.
The [context pixel experiment](COMPOSITION.md#learning-which-surrounding-pixels-explain-a-conflict) learns to highlight the liquid or wire involved in a mismatch and checks when extending the mask is reliable.
The [missing material experiment](COMPOSITION.md#finding-missing-material-between-visible-parts) tests how normal photos can reveal a missing wire or liquid even when the remaining parts look plausible.
The [linked material experiment](COMPOSITION.md#learning-where-a-connection-belongs) measures missing, extra and misplaced material relative to learned landmarks. It reports whole-frame cases separately.
The [background prediction experiment](COMPOSITION.md#distinguishing-exposed-background-from-surface-damage) tests whether visible texture supports a missing connection and measures the effect of overlapping ends.
The [local compatibility experiment](COMPOSITION.md#learning-compatible-attachments-and-component-sizes) learns which attachment positions agree and which end sizes go with the material between them.

See the [missing-component experiment](COMPOSITION.md#missing-component-masks-after-camera-shifts) for results on shifted images and the effect of cropping.
The [crop experiment](COMPOSITION.md#learning-when-a-part-is-cropped) compares a learned visibility check with a fixed cutoff.
The [spatial experiment](COMPOSITION.md#where-should-the-center-of-a-visible-part-be) learns where to look for evidence inside each missing part’s predicted region.
The [role scan](COMPOSITION.md#checking-several-missing-components-in-one-photograph) checks all expected positions, including when several parts are missing.
The [surplus experiment](COMPOSITION.md#learning-compartment-boundaries-from-normal-counts) learns boundaries by observing how parts move across normal photographs.
The [joint vacancy experiment](COMPOSITION.md#when-the-whole-inventory-looks-empty) tests whether the visible parts of a tray help explain a cropped compartment.
The [surface contrast experiment](COMPOSITION.md#learning-which-surface-changes-are-unusual) covers structural defects. The [material boundary experiment](COMPOSITION.md#learning-how-far-a-material-boundary-moved) tests how precisely the detector can locate a change in the amount of each material.
The [neural boundary check](COMPOSITION.md#learning-when-a-material-boundary-is-visible) compares a learned decision with the width rule on real breakfast boxes and simulated thin strips.
The [directional material experiment](COMPOSITION.md#learning-which-material-expanded) learns the initial displacement alarm and improves breakfast-box logical Dice to 90.52% and 90.77% across two seeds.
The [narrow mark experiment](COMPOSITION.md#detecting-a-narrow-mark-in-a-textured-material) recovers one structural miss and compares neural scoring with a simple contrast ratio.
See the [screw-bag experiment](COMPOSITION.md#finding-a-small-extra-part) for the optional check for smaller extra parts.

Read the [beginner’s guide](NORMAL_PARTS_EXPLAINED.md) for a step-by-step explanation of the experiment.

[Normal parts](NORMAL_PARTS.md) trains a motion autoencoder, masked component
predictor and pixel classifier on normal views. It discovers moving regions
without product-specific coordinates. The guide covers reproduction,
ablations, calibration and limitations. Run `python -m normal_parts --help`
for the evaluation and single-image interface.

[Predicting a missing location from visible patches](COMPOSITION.md#predicting-a-missing-location-from-visible-component-appearance) reduced average position error from 91.92 to 77.80 pixels in a [shifted photograph experiment](normal_parts_role_camera_results.json) across five products and two seeds. This measures hidden landmarks in normal images. The [coordinate controls](normal_parts_role_completion_results.json) separate the effects of appearance and geometry. Anomaly-mask Dice remains a separate evaluation.

The [integrated five-product benchmark](COMPOSITION.md#five-product-refits-with-all-three-localization-changes) passed all 15 pooled Dice targets at seeds 42 and 7. [Recounts of all 1,568 images per seed](normal_parts_integrated_benchmark_results.json) show 23 structural defects with zero overlap at both seeds, down from 27. Breakfast boxes account for 15 of those misses. Development used benchmark feedback.

A [separate learned compartment counter](COMPOSITION.md#learning-counts-in-repeated-compartments) replaced the fixed missing and extra area cutoffs. The [pushpin refits](normal_parts_zone_count_results.json) reproduced all final masks at both seeds. The standalone count stage showed mixed results under simulated brightness changes.

The [five-product surface benchmark](COMPOSITION.md#five-product-refits-with-component-surface-and-alignment-checks) passed all 15 pooled Dice targets at seeds 42 and 7. The [pixel recount](normal_parts_surface_benchmark_results.json) covers 1,568 test images per seed. All logical defects had some overlap, while 27 structural defects were missed at both seeds. [Resampling whole images](COMPOSITION.md#sensitivity-to-the-test-image-mix) shows how sensitive the structural results are to which images are included.

[Learning where unusual material appears](COMPOSITION.md#locating-unusual-material-inside-a-learned-subdivision) recovered breakfast-box structural image 028 at both seeds. The [two full refits](normal_parts_material_tail_results.json) improved mean structural Dice by 0.96 percentage points without changing any other image's pixel counts. Fifteen structural misses persisted at both seeds.

[Trimming background from mobile component outlines](COMPOSITION.md#trimming-background-from-mobile-component-outlines) raised screw-bag structural Dice from 85.16% to 85.50% and from 85.25% to 85.48% in [two refits](normal_parts_outline_results.json). The option remains off by default because pixel AUROC and AUPRO declined and the same defects were missed.

A [separate connector experiment](COMPOSITION.md#learning-how-much-color-can-vary-on-a-moving-component) learned how color varies across aligned components. The [connector refits](normal_parts_registered_color_results.json) reduced shared structural misses from six to three without new clean alarms. Both studies used feedback from benchmark failures during development.

[Predicting hidden color on a component surface](COMPOSITION.md#predicting-hidden-color-on-a-component-surface) recovered a previously missed cut on breakfast-box image 052 at both seeds. Mean Dice per structural defect improved by 0.63 and 0.62 percentage points. The [full breakfast-box refits](normal_parts_ring_results.json) show 17 structural misses shared across seeds. Add `--learn-rings` to the relationship benchmark to enable this experimental check.

[Distinguishing a shifted detail from a shifted frame](COMPOSITION.md#distinguishing-a-shifted-detail-from-a-shifted-frame) explains how `--rank-frames` recovered a displaced bottle label. Dice on image 053 rose from about 17.5% to over 93% at both seeds. The [bottle refits and controls](normal_parts_frame_rank_results.json) show unchanged structural results. A simple template comparison also chose the correct frame on this example.

[Predicting the missing end of a component](COMPOSITION.md#predicting-the-missing-end-of-a-component) uses partially hidden normal parts to learn where a shortened part should extend. With `--learn-continuation`, mean logical Dice per defective screw bag improved by 0.77 and 0.74 percentage points. The [two full refits](normal_parts_continuation_results.json) include the per-image counts and the validation comparison against two simpler methods.

[Predicting a hidden strip from its two sides](COMPOSITION.md#predicting-a-hidden-strip-from-its-two-sides) recovered a narrow cut on breakfast-box image 034. Adding `--learn-stripes` raised mean structural Dice per defective image by 0.86 percentage points at both seeds. The [full refits and controls](normal_parts_stripe_results.json) show 16 structural defects still missed at both seeds.

[Five-product refits with independent relationship checks](COMPOSITION.md#five-product-refits-with-independent-relationship-checks) passed all 15 pooled Dice targets at seeds 42 and 7. The detector overlapped all 561 logical defects at both seeds after learning to check material substitutions and using attachment compatibility independently of distance. The [per-image recount](normal_parts_relationship_benchmark_results.json) still shows 29 structural misses shared across seeds, including 18 breakfast boxes. These results are retrospective.

[Choosing relationships from held-out predictions](COMPOSITION.md#choosing-relationships-from-held-out-predictions) removes the requirement for perfect validation accuracy when selecting context links. With 16 validation examples the old rule often trusted the lower bottle label. The new selector rejected it at both seeds. The [normal-image audit](normal_parts_link_evidence_results.json) tests smaller validation sets, shuffled links and rotations. Add `--cross-fit-links` to `--context-views` in the benchmark.

[Predicting hidden pixels along a connection](COMPOSITION.md#predicting-hidden-pixels-along-a-connection) recovered three previously missed structural connector defects at both seeds. Mean Dice per structural defect rose by about 2.7 percentage points. Six defects still had no overlap at either seed. The [connector refits](normal_parts_section_results.json) used `--context-views --learn-sections`.

[Five-product benchmark with masked context](COMPOSITION.md#five-product-refits-with-masked-context) passed all 15 pooled Dice targets at seeds 42 and 7. A neural classifier learns which parts predict their surroundings. The revised masks improved all 22 fruit–liquid mismatches at both seeds. Bottle logical Dice reached 90.32% and 89.36%, with lower precision and higher recall. The other four products retained identical maps. [Per-image results](normal_parts_view_benchmark_results.json) still show 32 structural misses shared across seeds. Run `python -m normal_parts.benchmark views.json "$root1" "$root2" --context-views --seeds 42 7` on prepared product directories.

[Five-product benchmark with learned directions](COMPOSITION.md#five-product-refits-with-learned-directions) passed all 15 pooled Dice targets at seeds 42 and 7. The [direction network](COMPOSITION.md#learning-which-direction-a-part-extends) recovered every previously missed logical screw-bag defect. Across all five products, 32 structural defects still had zero overlap at both seeds. The [per-image results](normal_parts_benchmark_results.json) include both full refits for every product. Run `python -m normal_parts.benchmark result.json "$root1" "$root2" --seeds 42 7` with prepared product directories. The same options apply to each directory.

[Learning when to keep a whole color change](COMPOSITION.md#learning-when-to-keep-a-whole-color-change) recovered the last completely missed logical bottle defect at both seeds. The [audit](normal_parts_region_results.json) includes a controlled comparison of four ways to select regions. Use `--region-evidence` with the unified evaluator.

[Learning to localize overlapping ends](COMPOSITION.md#learning-to-localize-overlapping-ends) recovered three logical misses and one structural miss on splicing connectors at both seeds. Add `--learn-joins` to the unified evaluator. The [pixel recount and controls](normal_parts_join_results.json) include the remaining sensitivity to small shifts.

[Learning the layout decision](COMPOSITION.md#choosing-a-spatial-model-by-hiding-one-part) replaces the 95% spatial agreement cutoff with a comparison of two neural predictors on normal validation images. Add `--predict-layout` to the unified evaluator. The [separate surplus correction](COMPOSITION.md#when-a-surface-alarm-hides-an-extra-part) recovered two pushpin defects missed at seed 7. [Results and controls](normal_parts_layout_results.json) include both experiments.

[One fixed configuration across products](COMPOSITION.md#one-fixed-configuration-across-products) reproduced all 15 pooled Dice targets at seeds 42 and 7 across 1,568 test images. Run `python -m normal_parts.unified "$root" result-42.json --seed 42` on a prepared product directory. [The per-image counts](normal_parts_unified_results.json) show 40 defective images with zero overlap at both seeds. The detector still uses hand-designed rules to select learned models. All five categories informed development.

[Five-product localization experiment](COMPOSITION.md) reports the added pushpin and connector results, split history, per-image failures and reproduction steps. The [shared component experiment](COMPOSITION.md#shared-component-results-at-seed-42) compares learned landmarks, material regions and relationships across all five products.

[Three-category transfer experiment](TRANSFER.md) describes the shared
`--transfer` command, streamed dataset preparation and saved-map audit
for juice bottles, breakfast boxes and screw bags.

[How the three-product detector works](TRANSFER_EXPLAINED.md) walks through
the learning strategies, experiments and missed defects with illustrated examples.

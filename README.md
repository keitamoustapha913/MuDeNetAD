# MuDeNetAD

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

Read the [beginner’s guide](NORMAL_PARTS_EXPLAINED.md) for a step-by-step explanation of the experiment.

[Normal parts](NORMAL_PARTS.md) trains a motion autoencoder, masked component
predictor and pixel classifier on normal views. It discovers moving regions
without product-specific coordinates. The guide covers reproduction,
ablations, calibration and limitations. Run `python -m normal_parts --help`
for the evaluation and single-image interface.

[Three-category transfer experiment](TRANSFER.md) describes the shared
`--transfer` command, streamed dataset preparation and saved-map audit
for juice bottles, breakfast boxes and screw bags.

[How the three-product detector works](TRANSFER_EXPLAINED.md) walks through
the learning strategies, experiments and missed defects with illustrated examples.

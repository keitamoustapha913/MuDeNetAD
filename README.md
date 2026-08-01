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

Training uses a weighted non-dilutable reconstruction loss for both `A -> T`
and `R2 -> A`. At each feature level it combines the global mean spatial error,
the single worst spatial error in the batch, the mean of the worst 5% of
spatial errors, and the average of each image's worst spatial error:

```text
loss = 1.00 * mean
     + 0.05 * global worst
     + 0.25 * top-k worst
     + 0.05 * per-image worst
```

This keeps sparse, large reconstruction errors from disappearing while the
global mean remains dominant. Change the hard-location fraction with
`--loss-topk-fraction`; for example, `--loss-topk-fraction 0.01` uses the worst
1%. The four coefficients are configurable with `--loss-mean-weight`,
`--loss-global-worst-weight`, `--loss-topk-weight`, and
`--loss-per-group-worst-weight`.
Because this objective has a different scale from the previous mean-MSE loss,
start a new run instead of resuming a checkpoint created with the old loss.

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

## Inference

Run inference with a calibrated `best.pt` or `last.pt` checkpoint. The command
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

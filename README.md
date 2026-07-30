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
These are display-only visualizations; validation losses and checkpoint
selection remain separate from the visualization normalization.

## Inference

Run inference with a trained `best.pt` or `last.pt` checkpoint. The command
saves one color PNG heat map, one image overlay, and aggregate raw scores in
`scores.csv` per input image.

```bash
uv run python inference_mudenet_logical.py \
  --checkpoint runs/mudenet_logical/best.pt \
  --input /data/mvtec_loco/breakfast_box/test \
  --output-dir runs/mudenet_logical_inference
```

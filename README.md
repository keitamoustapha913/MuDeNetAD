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

## Inference

Run inference with a trained `best.pt` or `last.pt` checkpoint. The command
saves one PNG heat map per input image, along with aggregate scores in
`scores.csv`.

```bash
uv run python inference_mudenet_logical.py \
  --checkpoint runs/mudenet_logical/best.pt \
  --input /data/mvtec_loco/breakfast_box/test \
  --output-dir runs/mudenet_logical_inference
```

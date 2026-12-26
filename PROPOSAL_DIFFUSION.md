# Checking the edges of enlarged components

The previous inspector took the union of a neural prediction and a projected part shape. That could turn a small reflection into a much larger warning. Two such warnings at seed 42 covered 10,230 pixels with no overlap with a defect. We investigated them because they contributed substantial false area even though only two photographs were affected.

The new check uses the same component appearances learned from normal images. If the network covers less than half of the projected shape, we compare the color of the unsupported part with the agreed area and the surrounding pixels. A closer match to the surroundings rejects the proposal. For a neural mask larger than the projection, we let background evidence spread into the disputed area. It spreads more easily between similar colors. Pixels accepted by both sources remain fixed. This is a designed correction and adds no product coordinates.

## Retrospective comparison

The table gives pooled structural Dice on screw bags. The two columns use the same test images with different training seeds. We refit the enlarged component model on normal photographs and evaluated all 341 images per seed. The comparison reuses the [previous integrated predictions](REGION_REPAIR.md) for the other stages.

| Rule | Seed 42 | Seed 7 |
|---|---:|---:|
| Previous | 65.29% | 66.84% |
| Only pixels supported by both sources | 63.55% | 65.39% |
| Only the projected shape | 63.39% | 65.88% |
| Refine every outline | 66.58% | 68.00% |
| Refine broad neural predictions | 65.82% | 68.08% |
| Check color support alone | 67.61% | 66.84% |
| Check support and refine broad predictions | 68.22% | 68.08% |

Mean Dice per damaged image increased from 49.33% to 49.57% and from 50.15% to 50.54%. Both fits still missed 27 of 82 damaged bags. Clean alarms fell from six to five at seed 42 and stayed at six at seed 7. The change in logical Dice at seed 42 comes from that clean image. The logical defect predictions stayed unchanged.

The gains are concentrated in a few photographs. On damaged bag 075 at seed 42 the correction lost 947 correctly localized pixels. The procedure was developed with benchmark feedback. It needs independent validation.

## Reproduce

From the repository root, set ROOT to the screw-bag dataset. Use an existing empty directory for OUT. The first command recreates the stage archive. Replay checks the earlier calibration and proposal counts. It infers a match from equal counts. The integrated inspector compares actual masks pixel by pixel.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m normal_parts.proposal_diffusion_check "$ROOT" "$OUT/stage.json.xz"
xz -dc "$OUT/stage.json.xz" | cmp - <(xz -dc normal_parts_proposal_diffusion_results.json.xz)
python -m normal_parts.proposal_diffusion_results
python -m unittest tests.test_proposal_diffusion
for seed in 42 7; do
    python -m normal_parts.repeated_inspector_check "$seed" "$ROOT" "$OUT" --boundary
done
```

## Integrated verification

Both fresh fits of the full inspector at this stage matched the selected route, ground-truth area, overlap and predicted area for every photograph (341 × 2). The comparison checks counts and does not establish pixel-for-pixel identity. Run `python -m normal_parts.proposal_diffusion_results --live normal_parts_proposal_diffusion_live.json.xz` to verify the archived fits.

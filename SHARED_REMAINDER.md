# What remains around the learned objects?

On breakfast box 017 one run missed the loose peel and the other marked the entire compartment. The [previous check](SHARED_OVERHANG.md) found an oversized object by measuring how far it extended into a usually empty boundary. Loose pieces can also lie entirely within the area where objects belong.

The [remainder review](normal_parts/shared_remainder.py) uses the same neural landmark detector and its estimate of typical object size. It only acts when the estimated object count is normal. We use a saturation threshold from healthy photos to separate colored material from the tray. After covering each predicted object with a disk, we measure the largest connected patch left in the compartment. We compare five disk radii from 1 to 1.6 times the learned radius.

A disk can leave a narrow rim along the edge of a healthy object. We compare the raw remainder with a morphological opening that removes thin slivers. The opening uses a disk of radius 15% of the learned radius. We calibrate the largest residual area separately for each setting on healthy validation images. These are geometric assumptions built into the review. The network supplies the centers and training data determine the scale.

## Choosing an outline

Require excess area at the original radius before opening and at 1.45 and 1.6 times the radius after opening. The latter area must shrink as the disks grow. This rejects cases where an entire compartment changes independently of the landmark locations. If an existing warning covers more than twice the opened area at 1.45, require the area at 1.6 to exceed 150% of the validation maximum. Use the opened region at 1.3 when it exceeds its healthy limit, otherwise use 1.45.

The raw comparison keeps these eligibility checks but returns the unfiltered mask at that scale only when it exceeds its own validation limit. It is an outline comparison, not an independent test of the eligibility criteria.

| Breakfast box method | Structural Dice | Mean per damaged photo | Hits out of 90 |
|---|---:|---:|---:|
| Previous | 84.64 / 82.04% | 41.34 / 38.96% | 54 / 52 |
| Raw outline | 84.80 / 84.13% | 42.18 / 40.48% | 55 / 53 |
| Opened outline | **85.08 / 84.32%** | **43.44 / 40.84%** | **56 / 53** |

Pairs give seeds 42 and 7. Only 008, 016 and 017 changed. The new warning on 017 covers 4,798 of 5,580 defective pixels with 5,832 predicted pixels in both runs. This loses 782 correct pixels in the second run, while removing over 75,000 extra pixels. Healthy and logical counts remain unchanged. The first run passes 14 pooled targets, the second passes 13. Only three photos drive this improvement and the thresholds were chosen retrospectively. Neither this result nor repeated fits on the same images establish generalization.

## Reproduction

Set ROOT to the extracted breakfast box directory. Fresh fits of the new stage reproduced proposal scores and counts on all 275 photos at both seeds. The earlier predictions and the remaining products use archived counts. We did not refit the complete five-product pipeline.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
for seed in 42 7
do
  python -B -m normal_parts.shared_remainder_check "$ROOT" "$seed" --verify
done
python -B -m normal_parts.shared_remainder_report
python -B -m unittest tests.test_shared_remainder
```

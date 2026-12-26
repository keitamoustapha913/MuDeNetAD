# Learning where a tear ends

On damaged bag 001, the detector highlighted a narrow strip along the side of the bag. The estimated normal outline was slightly displaced from the photographed edge. This made a healthy seam look like a continuation of the tear. The warning covered 2,979 pixels and only 956 lay inside the annotation. Both main runs had this problem.

## The training exercise

The [outline estimator](MASKED_OUTLINE.md) learns how the foreground moves in good photos. We placed elliptical cutouts on that learned boundary and measured where previously visible foreground disappeared. A small neural network received the apparent depth of each gap, the usual variation at that location and summaries of surrounding pixels at three scales. It learned to distinguish erased material from normal edge variation. No fixed bag coordinates or hand-drawn cut outlines were needed.

We considered an existing warning only if at least half of it overlapped the expanded gap predicted by the outline estimator. The network selected pixels within the warning where evidence for a gap was strongest. We retained the original warning near those pixels. With no support we kept the original. This check can only trim. It cannot detect an overlooked tear.

## Testing on new shapes

We calibrated on elliptical cutouts in 30 good validation photos. We used the other 30 photos for four triangular cutouts each, with the same 120 trials at both starts. We measured the initial gap warning and included every miss. The fixed rule requires one unit of depth on the reduced outline grid. The learned rule uses the fifth percentile of scores on erased pixels from the calibration exercise. Both methods keep pixels within a 12-pixel radius of the evidence.

| Method | Pooled Dice | Extra pixels | Correct pixels | Complete misses |
|---|---:|---:|---:|---:|
| Initial gap warning | 62.21% | 110,881 | 95,691 | 24 |
| Fixed rule | 67.44% | 87,021 | 95,691 | 24 |
| Learned rule, start 42 | 73.35% | 64,156 | 95,691 | 24 |
| Learned rule, start 7 | 73.05% | 65,238 | 95,691 | 24 |

These are synthetic black cutouts. Real tears can have ragged, reflective edges. The 120 trials reuse 30 photographs. The 12-pixel radius and the choice of calibration percentile are engineering decisions.

## Benchmark comparison on saved warnings

Here we used all 60 validation photos for calibration. We checked the saved [trimmed detector](BOUNDED_GROWTH.md) on 341 images per start. This is a separate comparison from the simulated cuts. The [rotation](DIM_REPETITION.md), [surface](COMPACT_FINISH.md) and [outline](ALTERED_PARTS.md) corrections come later in the research history and are absent from this baseline.

| Method | Start 42 | Start 7 |
|---|---:|---:|
| Initial structural Dice | 73.27% | 76.80% |
| Fixed depth, 12 pixels | 73.57% | 77.09% |
| Neural, 95% calibration retention, 12 pixels | 73.63% | 77.16% |

The neural correction changed four and five photographs respectively. On bag 001 the warnings shrank to 1,487 and 1,506 pixels, retaining all 956 correct pixels. The pooled improvement depends heavily on this image. Paired bootstrap intervals for the gains include zero. The test benchmark informed the investigation and selection of settings. We also screened three other distances, other calibration levels, local training variation and maximum validation depth.

## Reproduction

Use the [trimmed cache](PATCH_DENSITY.md), the screw-bag root and separate output folders. Group the PRACTICE and CONTROL reports by seed in `normal_parts_gap_practice.json.xz` and `normal_parts_gap_control.json.xz` respectively.

```sh
python -m normal_parts.gap_support ROOT CACHE normal_parts_gap_support.json.xz
for seed in 42 7; do
    python -m normal_parts.gap_practice "$seed" ROOT CACHE PRACTICE
    python -m normal_parts.gap_control "$seed" ROOT CONTROL
done
python -m normal_parts.gap_support_results
python -m normal_parts.gap_control_results
python -m unittest tests.test_gap_support
```

The experimental flag `--gap-practice` in `normal_parts.repeated_inspector_check` includes the earlier outline correction before trimming. Full runs are needed to measure the interaction.

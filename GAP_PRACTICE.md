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

## Full runs with both outline corrections

| Training start | Before trimming | After trimming | Mean per damaged bag after trimming | Complete misses |
|---|---:|---:|---:|---:|
| 42 | 74.68% | 74.99% | 63.48% | 16 of 82 |
| 7 | 79.10% | 79.48% | 68.65% | 11 of 82 |

Trimming changed six and five damaged photos respectively. On unchanged inputs the integrated counts matched the isolated comparison. Two inputs at start 42 showed an interaction. The previous network extended warnings on 000 and 003. Trimming then removed 60 and 58 correct pixels respectively from those warnings, while removing only three extra pixels between them. Both final warnings still covered more correct pixels than the original trimmed detector. There were no interactions at start 7. Neither run changed any logical counts, clean alarms or complete misses.

Paired 95% bootstrap intervals for the pooled gains were −0.24 to +1.31 and −0.13 to +1.35 percentage points. The improvement on these photographs does not establish a reliable benefit on new bags. Training used good photos and artificial edits. Development decisions used the current benchmark.

For each seed run `python -m normal_parts.repeated_inspector_check SEED ROOT OUTPUT --gap-practice`. Group the reports by seed in `normal_parts_gap_live.json.xz` and run `python -m normal_parts.consent_progress --trim`. The latter checks all 682 evaluations, reports interactions and carries forward earlier verified results for the other four products.

## Protecting an expansion supported by a second network

When the calibrated neural outline adds pixels, the experimental inspector keeps the expanded warning. Otherwise the tear check operates normally. The initial comparison replays the verified counts because expansion can only add pixels. At start 42 this preserves 118 correct pixels and three extra pixels across bags 000 and 003, raising structural Dice from 74.99% to 75.04%. Start 7 stays at 79.48%. No logical or good-image counts change. This addresses only two known interactions and the bootstrap interval includes zero.

Use a new CACHE folder and run `python -m normal_parts.warning_cache ROOT SEED CACHE/SEED.bin.xz --protected-growth` for both starts. Run `python -m normal_parts.protected_results --verify ROOT CACHE` to check the packed masks against the replay on every photo. Omitting `--verify ROOT CACHE` computes the count replay alone.

Two fresh fits with protected growth reproduced the replay on all 682 evaluations. We unpacked every prediction and recomputed predicted area, annotated area and intersection from the benchmark masks. All counts matched. The compressed mask cache remains local.

# Which surface warnings deserve a second look?

The [patch detector](SHARED_SURFACE_SWAP.md) missed every damaged pixel in 30 and 39 breakfast box photos. We checked whether it saw any warning inside the damaged area before its final decision. In each run, 23 blank predictions had actual damage inside a discovered item crop. In 14 and 12 of these photos, a positive response touched the damage. Some useful evidence was being discarded. Lowering the threshold alone also picks up harmless variation.

## How the second check works

Imagine a faint mark on a piece of fruit. A single bright point in the warning map might be noise. We look at the whole connected mark and ask two questions.

1. Does it resemble marks caused by simulated damage?
2. Is the total strength of the warning unusual for this kind of item?

The first answer comes from a small neural network. We take the first 96 healthy training photos and make three fresh synthetic patch exchanges per discovered item using healthy donors. A positive example has more than a quarter of its warning pixels inside the synthetic edit. Negative examples are warnings on untouched training items. Neither class requires a real defect annotation.

Each connected region of positive three-by-three smoothed scores provides nine measurements. They describe total, average and peak strength, average and peak strength relative to normal local variation, area on a log scale, bounding box fill, aspect ratio and distance from the crop center. A classifier with 16 hidden units learns from these measurements for 200 steps with class balancing.

For each learned item group, both the classifier score and the total strength must exceed their respective maxima on healthy training and validation examples. We preserve every existing nonempty prediction. For a new warning we keep pixels above 75% of its smoothed peak. This last choice was made after comparing outlines on the development benchmark.

## What changed

Pairs show seeds 42 and 7 on the same 275 photos. A hit means at least one correct pixel.

| Decision | Physical hits of 90 | Healthy alarms of 102 | Structural Dice | Mean Dice per damaged photo |
|---|---:|---:|---:|---:|
| Previous | 60 / 51 | 1 / 3 | 87.772 / 87.158% | 50.117 / 43.477% |
| Learned score alone | 63 / 52 | 4 / 8 | 87.301 / 87.085% | 51.150 / 44.402% |
| Total strength alone | 61 / 52 | 2 / 3 | 87.323 / 87.212% | 50.310 / 44.402% |
| Both, full outline | 61 / 52 | 1 / 3 | 87.589 / 87.212% | 50.310 / 44.402% |
| **Both, strongest core** | **61 / 52** | **1 / 3** | **87.779 / 87.169%** | **50.649 / 43.752%** |

The first run recovered photo 065. The full outline covered all 746 damaged pixels but marked 7,833 pixels. The smaller outline marked 374 pixels, including 268 correct ones. The second run recovered photo 057. Shrinking the outline reduced correct pixels from 1,536 to 280 of 1,979. All 280 were correct. Keeping the core improved pooled and mean Dice over the previous inspector in both runs, although the full outline performed better for the second run. Neither recovered photo was a new hit in both runs.

Logical Dice stayed at 86.107 / 84.746%. Combined Dice rose from 86.515 / 85.362% to 86.517 / 85.364%. These gains are small. Test feedback informed the design, and the two training runs share the same photos. Independent evaluation is still needed. The feature choices, decision rule and outline fraction remain hand-designed.

## Reproduction

Run from the repository root with the five dataset paths in the order shown. Use the existing vision environment.

```bash
for seed in 42 7; do
  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .artifacts/vision/bin/python -B \
    -m normal_parts.shared_surface_rank_report "$seed" \
    ~/Downloads/juice_bottle .artifacts/cross/{breakfast_box,screw_bag} \
    .artifacts/five/{pushpins,splicing_connectors}
done
```

The command regenerates the previous masks for eligible products. During development we reused packed masks from the previous check, verified their scores against the archived report and separately replayed the new decision on saved crop responses. Only breakfast boxes qualified in either run. The report carries forward the other four products after checking eligibility on healthy images.

The [seed 42](shared_surface_rank_42.txt) and [seed 7](shared_surface_rank_7.txt) reports list logical Dice, logical hits, structural Dice, physical hits, combined Dice and healthy alarms. Recomputed rows also give mean structural Dice and the number of misplaced nonempty structural warnings. The quarter, half and core rows retain scores above 25%, 50% and 75% of each accepted region's peak.

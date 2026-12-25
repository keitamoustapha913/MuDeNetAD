# Finding a missing divider when every part is present

At seed 42 the [previous experiment](PEAK_OVERFLOW.md) produced no mask on 14 logical pushpin images. All 14 still had one detected part per learned position. Twelve annotations were in thin strips between parts. A correct count can therefore coexist with broken packaging.

## How the detector learns

We connect two typical positions unless a third position is closer to both than they are to each other. On the median normal photograph we search near the midpoint of each pair for a bright or dark line separating them. We allow a small rotation and displacement. The line's width comes from the median brightness profile in normal training images. Matching each photograph to the template compensates for translation.

A small neural network learns to distinguish profiles sampled at these lines from profiles shifted toward either neighboring interior. We scan nearby offsets and retain the strongest response. We accept a position only if the weakest normal validation response exceeds the 95th percentile of the stronger interior responses. The initial alarm threshold lies halfway between those values.

The initial network alone flagged 27 / 25 clean pushpin photographs. After inspecting these errors we added two checks. The network must favor the interior class and the absolute center contrast must fall below its normal validation minimum. This confirmation rule is engineered. The model learns from normal photographs. Test errors informed development, so these results need independent evaluation.

## Results across five products

Pairs show seeds 42 / 7. A new mask can only fill an empty earlier prediction. Mean logical Dice includes all 561 logical test images, with misses counted as zero. Clean alarms count images out of 575.

| Method | Mean logical Dice | Misses | Clean alarms |
|---|---:|---:|---:|
| Previous experiment | 29.25 / 28.10 | 293 / 293 | 21 / 38 |
| Calibrated contrast | 30.47 / 29.46 | 283 / 282 | 21 / 38 |
| Network alone | 30.97 / 29.72 | 274 / 275 | 46 / 59 |
| Require negative score | 31.00 / 29.72 | 274 / 275 | 23 / 41 |
| Require negative score and weak contrast | **31.00 / 29.72** | **274 / 275** | **21 / 38** |
| Shuffled labels with confirmation | 29.25 / 29.30 | 293 / 283 | 21 / 39 |

The confirmed model recovered 12 pushpin cases at both seeds and 7 / 6 bottle cases with no additional clean alarms. It produced no changes for breakfast boxes, screw bags or connectors. Some of the benefit comes from searching between components. The shuffled control still recovered ten defects at seed 7. A strip can also intersect a bottle defect by chance, so overlap alone cannot establish that the model learned the semantic relationship.

| Pushpin logical score | Before | With confirmation |
|---|---:|---:|
| Mean Dice | 61.55 / 58.26 | 70.96 / 67.22 |
| Pooled Dice | 80.62 / 79.48 | 80.85 / 79.67 |
| Zero-overlap cases out of 91 | 16 / 17 | 4 / 5 |

## Can the same separators outline a vacant compartment?

We intersected the half-planes facing each position and reflected a boundary when the opposite neighbor was absent. We tested this only for missing-only alarms where each position had at least two neighbors and most separators passed normal calibration. Only pushpins qualified. With estimated edges and translation correction, pushpin pooled logical Dice changed to 81.87 / 76.56 and mean Dice to 71.08 / 65.21. Simply dividing at the midpoint and correcting translation gave 82.27 / 76.94 pooled and 69.86 / 64.22 mean. These improvements did not repeat across seeds. We retain the earlier vacancy footprints and add only confirmed separator detections.

## Reproduction

The [strip archive](normal_parts_neighbor_strip_results.json) contains validation limits and per-image counts. The [compartment archive](normal_parts_neighbor_cell_results.json) contains the projection comparison. The first three strip controls reproduced their original results exactly in a second fit. Run from the repository root in the vision environment with all datasets unpacked.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
roots=("$HOME/Downloads/juice_bottle" .artifacts/cross/{breakfast_box,screw_bag} .artifacts/five/{pushpins,splicing_connectors})
for model in neighbor_strip neighbor_cell; do
    out=$(mktemp -d)
    for seed in 42 7; do
        python -m "normal_parts.${model}_check" "$seed" "${roots[@]}" > "$out/$seed.json"
    done
    python -m "normal_parts.${model}_results" "$out" | cmp - "normal_parts_${model}_results.json"
    python -m "normal_parts.${model}_results"
done
python -m unittest tests.test_neighbor_strip tests.test_peak_overflow tests.test_slot_density tests.test_area_landmarks tests.test_exposure
```

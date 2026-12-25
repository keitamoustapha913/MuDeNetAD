# When the contents are present but the whole compartment is marked

In one breakfast-box image the detector highlighted over 90,000 pixels. The annotated defect covered only 363 pixels. The inventory network had already found the expected contents with high confidence. This suggested a question we could test using normal images. Is there a smaller area with unusually strong local contrast?

## A check for stable detail

For each pixel, compare its brightness with the average in three surrounding squares of width 5, 15 and 41. Learn the mean and standard deviation of these differences at each position from normal photographs. Use the largest nearby deviation in a 3 × 3 neighborhood plus two brightness units to tolerate small shifts and avoid division by zero.

We smooth the absolute standardized differences over windows of width 3, 5 and 9 respectively. A peak must exceed the maximum for its scale on held-out good photographs. We then include connected pixels above half that threshold.

The check only runs when the existing prediction exactly equals the learned inventory region and the network confirms the expected contents with at least its calibrated confidence. Keep the existing prediction if the proposed mask is empty or no smaller. No product name or fixed component coordinates enter this decision. These conditions and scales are engineered. We investigated the rule after examining benchmark errors.

## What changed?

The only changed image at either seed was breakfast-box structural example 003. The initial predictions covered 149 / 117 defective pixels out of 91,936 / 90,432 highlighted pixels. The revised prediction covered 34 defective pixels out of 34 highlighted. It still missed 329 of the 363 annotated pixels. The improvement comes from reducing excess marked area on one image. It supplies little evidence about performance on other defects.

| Breakfast box | Structural Dice | Mean structural Dice | Combined Dice | Structural misses |
|---|---:|---:|---:|---:|
| Before, seeds 42 / 7 | 81.68 / 77.60 | 35.54 / 32.35 | 85.45 / 84.10 | 44 / 48 |
| Smaller warning | 84.47 / 80.01 | 35.73 / 32.54 | 86.11 / 84.72 | 44 / 48 |

Logical Dice stayed at 86.51 / 85.77. Good-image alarms stayed at 2 / 5. Neither run reached 85% structural Dice.

## Why limit the correction?

We also tried using stable detail to fill empty predictions across all five products. At the maximum validation threshold that recovered overlap on 3 / 4 more damaged images, but added 16 false alarms in each run. Pooled structural Dice across products fell from 67.95 / 68.82 to 67.81 / 68.69. Stable image coordinates are a poor guide when parts move freely.

The [normal contrast evidence](normal_parts_stable_detail_results.json.xz) is deterministic and reused for both seeds. The inventory and baseline predictions are fitted independently at each seed. The replay compares the [inventory observations](normal_parts_material_guard_results.json) with registered counts and separately fitted orientation proposals. The [integrated refits](normal_parts_stable_detail_live.json.xz) matched route, activation, support and all predicted, annotated and overlapping pixel counts on 275 breakfast-box photographs per seed. Run `python -m normal_parts.stable_detail_results --live normal_parts_stable_detail_live.json.xz` to check the saved evidence.

## Reproduction

```bash
set -eo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m unittest tests.test_stable_detail
roots=("$HOME/Downloads/juice_bottle" .artifacts/cross/{breakfast_box,screw_bag} .artifacts/five/{pushpins,splicing_connectors})
out=$(mktemp -d)
for root in "${roots[@]}"; do
    python -m normal_parts.fine_surface_check 42 "$root" "$out" --detail
done
for seed in 42 7; do
    python -m normal_parts.body_refit_check "$seed" .artifacts/cross/breakfast_box --detail > "$out/$seed.json"
done
python -m normal_parts.stable_detail_results "$out" | cmp - <(xz -dc normal_parts_stable_detail_results.json.xz)
python -m normal_parts.stable_detail_results --live "$out"
```

## Could a perfect fallback solve the remaining problem?

We asked what would happen if every damaged photograph with an empty prediction received a perfect outline. All existing warnings and all good-image errors stay fixed. This is a hypothetical upper bound calculated from annotations for diagnosis only. It is not a measured model score.

| Product | No warning, seeds 42 / 7 | Warning in wrong place | Best possible structural Dice from filling empty predictions alone |
|---|---:|---:|---:|
| Juice bottle | 34 / 34 | 1 / 3 | 66.97 / 69.20 |
| Breakfast box | 39 / 42 | 5 / 6 | 88.55 / 84.26 |
| Screw bag | 44 / 41 | 8 / 7 | 76.32 / 69.20 |
| Pushpins | 43 / 45 | 4 / 2 | 59.72 / 64.59 |
| Splicing connectors | 39 / 37 | 3 / 4 | 43.83 / 54.17 |

In both runs 199 of the 432 damaged products received no warning. Even perfect recovery on these images would leave four products below target at both seeds. The next detector needs to revise existing masks as well. A logical mismatch may implicate an entire component while physical damage may affect only a small portion of it.

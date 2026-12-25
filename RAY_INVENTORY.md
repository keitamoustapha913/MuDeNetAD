# Finding complementary parts from the directions around landmarks

The [scene totals experiment](CELL_TOTALS.md) learned measurements across all cells but missed nearly every logical screw-bag defect. Earlier work found two different families of moving parts. A [compact inventory model](normal_parts/set_balance.py) already detects many errors involving small repeated components. The other family has a distinctive landmark near one end. We asked whether the network could learn which direction to inspect and which part of the view distinguishes two roles without receiving orientation labels or endpoint coordinates.

## What the network sees

We refit the existing [landmark detector](normal_parts/area_landmarks.py) on normal training images. On screw bags it selected two landmarks. The [new network](normal_parts/ray_inventory.py) samples 72 equally spaced directions around each one. Each ray has 40 samples along its length. At each sample we compare brightness on the centerline with the mean across seven lateral positions. A positive value favors a bright strip against a darker background.

The network learns how much each of the 40 distances matters when scoring a direction. It averages the profiles using the resulting attention weights and maps each averaged profile to a number between −1 and 1. Training encourages the numbers in a normal photograph to sum to zero while retaining variation between individual landmarks. No names or lengths are supplied. We use the sign to split the landmarks into two roles and learn the most frequent count of positive signs.

For a conflicting inventory we highlight all candidates for the overrepresented role. Median profiles from the two roles identify a distance interval where the appearances differ most. We project this interval along each candidate's strongest direction. The projected strip width is the landmark radius. The two-role assumption, bright centerline preference, sampling extent and projection are engineered. The network has no mechanism to infer an arbitrary number of roles.

We explored several ways of measuring ray contrast on normal screw-bag images before this comparison. The first unrestricted direction network produced opposite signs on only 27 / 36 of 60 validation pairs. Replacing raw brightness with centerline contrast and reducing the number of learned parameters changed several things at once. The comparisons below isolate the contribution of learning radial weights within the revised model.

## Same 72-direction model on all five products

Pairs show seeds 42 / 7. Agreement is the fraction of normal validation images with the most common training count. It measures internal consistency, not verified component identity. Mean logical Dice is a percentage across all logical test images, counting abstentions as zero. Each product has its own normal fit.

| Product | Landmarks | Agreement | Clean alarms | Mean logical Dice |
|---|---:|---:|---:|---:|
| Juice bottle | 2 | 98.15 / 98.15 | 0 / 1 of 94 | 0.85 / 1.26 |
| Breakfast box | 3 | 64.52 / 74.19 | 45 / 0 of 102 | 0.26 / 0.09 |
| Screw bag | 2 | 88.33 / 90.00 | 13 / 8 of 122 | 26.56 / 26.01 |
| Pushpins | 15 | 23.19 / 20.29 | 110 / 114 of 138 | 4.02 / 2.71 |
| Splicing connectors | 2 | 50.00 / 41.67 | 62 / 46 of 119 | 2.84 / 3.16 |

The two-role objective is a poor match for many repeated interchangeable parts. Even high agreement can be misleading. Bottle roles were consistent on normal images but barely localized real defects. Only the screw-bag study below adds a previously trained detector.

## Screw-bag comparison

We replay the [compact model's archived predictions](normal_parts_set_balance_results.json) first, keeping every nonempty mask. The ray method can fill only previously empty masks. The compact model alone reached 33.39% / 33.41% mean logical Dice and missed 89 of 137 logical defects at both seeds. The earlier [axis model](normal_parts/axis_balance.py) with learned intervals and direction reached 67.73% / 67.78% in the same replay.

**Fixed** gives every distance equal weight when scoring a direction. It still learns role assignments. **Shuffled** trains on randomly regrouped landmarks, preserving their individual appearances. **Learned** uses the original normal groupings and learns the distance weights. The finer sampling experiment was prompted by the screw-bag validation errors.

| Training and evaluation | Pooled logical Dice | Mean logical Dice | Misses of 137 | Clean alarms of 122 |
|---|---:|---:|---:|---:|
| Fixed, 72 directions | 81.46 / 81.24 | 57.62 / 57.80 | 34 / 34 | 11 / 8 |
| Shuffled, 72 directions | 81.29 / 81.14 | 54.96 / 58.79 | 41 / 29 | 20 / 16 |
| Learned, 72 directions | 81.52 / 81.28 | 59.94 / 59.41 | 28 / 30 | 13 / 8 |
| Learned at 72, evaluated at 144 | 81.47 / 81.19 | 58.69 / 58.10 | 28 / 31 | 12 / 10 |
| Fixed, 144 directions | 81.65 / 81.40 | 59.86 / 59.55 | 28 / 30 | 6 / 4 |
| Shuffled, 144 directions | 81.40 / 81.28 | 59.07 / 60.24 | 31 / 28 | 19 / 11 |
| Learned, 144 directions | 81.65 / 81.34 | 59.42 / 58.92 | 27 / 31 | 5 / 5 |

At 72 directions, learned distance weights improved mean Dice over equal weights by 2.32 / 1.61 percentage points. At 144 directions the fixed weights gave higher mean Dice at both seeds. Finer sampling during training reduced clean alarms with either approach. The learned 144-direction fit gave complementary signs on 56 / 57 of the 60 validation pairs and 117 of the 122 clean test pairs at both seeds.

Every screw-bag condition, including both shuffled controls, selected the same interval from sample 20 through 29. Individual appearances contain enough information to separate the two groups. We cannot attribute that separation to learning which objects go together. Keeping the genuine groups during training reduced clean alarms relative to shuffling at both resolutions, but the improvement in localization over shuffling did not hold across every comparison.

These pooled results depend heavily on the compact detector. The learned 72-direction model alone reached only 2.75% / 2.72% pooled logical Dice. The replay still trails the earlier axis model on mean Dice, and the full five-product detector remains unchanged. This is a retrospective benchmark, with no new blind product test.

## Reproduction

The [collector](normal_parts/ray_inventory_check.py) fits the landmarks and direction models from scratch. The [audit](normal_parts/ray_inventory_results.py) checks image coverage, target areas, role counts and the calibration evidence before replaying the compact detector. Independent screw-bag fits reproduced all original 72-direction results and both learned finer-sampling comparisons, including pixel counts. The two additional 144-direction controls and the four other products were run once per seed.

```bash
set -eo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
roots=("$HOME/Downloads/juice_bottle" .artifacts/cross/{breakfast_box,screw_bag} .artifacts/five/{pushpins,splicing_connectors})
out=$(mktemp -d)
for seed in 42 7; do
    python -m normal_parts.ray_inventory_check "$seed" "${roots[0]}" "${roots[1]}" "${roots[3]}" "${roots[4]}" > "$out/other.json"
    python -m normal_parts.ray_inventory_check "$seed" "${roots[2]}" --fine > "$out/bag.json"
    python - "$out" "$seed" <<'PY'
import json
import sys
from pathlib import Path
out = Path(sys.argv[1])
rows = json.loads((out / "other.json").read_text())
rows.update(json.loads((out / "bag.json").read_text()))
order = ("juice_bottle", "breakfast_box", "screw_bag", "pushpins", "splicing_connectors")
(out / f"{sys.argv[2]}.json").write_text(json.dumps({k: rows[k] for k in order}))
PY
done
python -m normal_parts.ray_inventory_results "$out" | cmp - normal_parts_ray_inventory_results.json
python -m normal_parts.ray_inventory_results
python -m unittest tests.test_ray_inventory tests.test_set_balance tests.test_axis_balance tests.test_cell_totals
```

The [archive](normal_parts_ray_inventory_results.json) contains the learned weights, selected intervals, validation agreement and per-image counts.

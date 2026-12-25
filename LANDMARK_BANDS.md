# Finding a transparent strip on a learned component

Breakfast boxes accounted for 16 of 33 structural misses at seed 42 and 19 of 37 at seed 7. A transparent layer can leave most of the underlying surface visible. In image 013 the earlier detector returned an empty mask at both seeds, even though the annotated layer covered 6,417 pixels. In image 036 the seed-7 prediction covered 120 pixels entirely outside the defect. Restricting corrections to empty masks would leave that error in place.

## What changed

[BandDetector](normal_parts/landmark_band.py) reuses the component centers, count and typical radius learned by the existing landmark detector on the regions route. It drops the extra peak beyond the expected count and rejects nonpositive landmark scores. This lets us use the [earlier strip experiment](COMPOSITION.md#finding-a-translucent-strip-across-a-component) without its separate foreground model. No product name or supplied coordinates enter the decision.

For each of 351 normal training images, the training procedure tries to cover a detected component with a simulated translucent strip. A candidate is positive if it overlaps the known synthetic strip with Dice above 75%. Normal surfaces and simulated elliptical patches provide negatives. This yielded 2,282 and 2,314 positive proposals across the two seeds. Many proposals come from the same photograph.

One neural classifier looks along each boundary over most of the component. Another combines those measurements with local changes in color. Each must beat its own maximum on the original normal training and validation images and have a sigmoid score above 0.95. The scores are classifier outputs, not calibrated probabilities of real damage. Each classifier selects a proposal independently. When both pass, we use the combined classifier's mask if it is larger than the previous prediction. We do not require spatial agreement between the two proposals.

## How the decision affects errors

All comparisons below use the same proposals and earlier pixel counts. Each rule can replace only a smaller mask. Clean alarms count all affected images among the 102 good test photographs, including earlier alarms.

| Rule | Clean alarms 42 / 7 | Structural misses 42 / 7 | Mean structural Dice 42 / 7 | Pooled structural Dice 42 / 7 |
|---|---:|---:|---:|---:|
| Earlier detector | 8 / 7 | 16 / 19 | 56.10 / 54.46 | 87.09 / 87.24 |
| Three-view agreement | 8 / 7 | 16 / 19 | 56.10 / 54.46 | 87.09 / 87.24 |
| Combined classifier alone | 12 / 7 | 16 / 17 | 56.29 / 56.32 | 86.43 / 87.62 |
| Both classifiers above normal maxima | 9 / 7 | 16 / 17 | 56.29 / 56.32 | 86.92 / 87.62 |
| Both above maxima and 0.95, empty masks only | 8 / 7 | 15 / 18 | 57.04 / 55.42 | 87.28 / 87.44 |
| Both above maxima and 0.95, including smaller masks | 8 / 7 | 15 / 17 | 57.04 / 56.32 | 87.28 / 87.62 |

The short view vetoed image 013 at both seeds. Dropping that veto recovered it, but using only normal maxima also caused two clean proposals at seed 42 and displaced a correct mark on image 043. One of those clean images already had an alarm. The additional 0.95 threshold excluded all three. The final rule changed only image 013 at seed 42 and images 013 and 036 at seed 7. It left logical and clean predictions unchanged. It still missed large defects 006 and 015 at both seeds.

We refit the landmarks and classifiers twice at each seed. Both runs produced identical normal limits, positive counts and candidate pixel counts on all 275 test images per seed. We checked counts rather than byte equality of the masks. The [archive](normal_parts_landmark_band_results.json) includes the second run's peak scores. Earlier stages and the other four products were replayed from counts. All 15 pooled goals passed at both seeds.

We chose the threshold and replacement policy after inspecting benchmark failures. The parallel-edge search, color contrast, simulated geometry and decision rules remain engineered. A larger layer could overwrite an unrelated correct mask. These results establish a retrospective gain on this benchmark. Independent products and blind evaluation remain open.

## Reproduce

Use the repository environment and the same extracted breakfast-box dataset as the five-product benchmark. Run from the repository root.

```bash
set -eo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
out=$(mktemp -d)
for seed in 42 7; do
    python -m normal_parts.landmark_band_check "$WORK/breakfast_box" "$seed" > "$out/breakfast_box_$seed.json"
done
python -m normal_parts.landmark_band_results "$out" | cmp - normal_parts_landmark_band_results.json
python -m normal_parts.landmark_band_results
python -m unittest tests.test_landmark_band tests.test_film_context
```

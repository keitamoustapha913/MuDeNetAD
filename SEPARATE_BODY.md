# Check whether the body remains when a landmark disappears

A missing screw and a screw with its head broken off can both lose a landmark. In the first case the benchmark marks the possible locations of a freely moving object. In the second it marks only the damaged end. The [shared detector](SHARED_COMPOSITION.md) sometimes highlighted over 130,000 pixels for fewer than 1,500 damaged pixels. [Training with hidden centers](HIDDEN_ANCHOR.md) failed on both headless examples.

## Learn an independent view of the part

We reuse the [texture network](normal_parts/mobile_texture.py). On normal photographs, automatically detected landmarks supply starting points. The existing procedure follows bright textured extensions to make provisional training masks. The network learns to find these extensions from grayscale and local detail. At inference it sees the image alone.

The [first version](normal_parts/orphan_body.py) groups connected pixels, estimates each group's main direction and removes the nearest group for each visible landmark. In case 030 the network's two regions joined. Removing a whole connected group erased the evidence we needed.

The [revised version](normal_parts/separate_body.py) first traces the supported portion of each visible object's axis. It clears a strip along that portion before grouping the remaining pixels. On normal validation images we measure the largest remaining area with all landmarks supplied and again with one withheld. The threshold is halfway between the 95th percentile of the first measurement and the 5th percentile of the second. In half-resolution pixels these bounds were 164.20 and 388.95 at seed 42, then 123.25 and 379.90 at seed 7. The first version had overlapping bounds at seed 42.

If a landmark is weak and the independent compact inventory is quiet, a sufficiently large remaining body challenges the shortage alarm. We use the surface prediction if available. Otherwise, we mark both possible ends because the inferred axis has no known direction. This costs precision. The compact check preserves a genuine inventory alarm on logical case 113 at seed 7.

## Screw-bag results

Pairs give seeds 42 / 7. Each row includes 137 logical defects, 82 structural defects and the same clean images. Dice columns use pooled pixels unless stated otherwise.

| Method | Logical Dice | Combined Dice | Structural Dice | Mean structural Dice per damaged image | Structural misses |
|---|---:|---:|---:|---:|---:|
| Previous joint detector | 95.61 / 95.35 | 91.28 / 88.56 | 7.66 / 4.92 | 19.06 / 9.87 | 56 / 63 |
| Remove whole groups, protect compact alarms | 95.61 / 96.32 | 93.82 / 94.39 | 13.93 / 18.21 | 20.97 / 13.19 | 56 / 64 |
| Clear supported axes, project both ends | 96.57 / 96.31 | 95.62 / 95.24 | 31.16 / 27.65 | 20.97 / 12.74 | 56 / 64 |
| Clear supported axes, prefer surface when available | 96.58 / 96.32 | 95.65 / 95.28 | 31.71 / 28.65 | 21.41 / 13.68 | 56 / 64 |

The last row changed only clean case 081 and four / seven physically damaged bags. Every logically defective image retained its pixel counts. The logical gain comes from shrinking the false alarm on 081. Four clean alarms remain at each seed. On case 030 the new mask covered 760 / 839 of 1,459 defective pixels, with 2,514 predicted pixels at both seeds. The old mask covered almost the entire enclosure. At seed 7 the new mask missed packaging damage on 007, where the old large mask happened to overlap 240 pixels. A detector for damage away from these components is still needed.

Across all five products the final comparison raised structural Dice from 37.46 / 34.87 to 43.87 / 43.98 and combined Dice from 85.63 / 84.78 to 86.85 / 86.69. Four products retain their earlier predictions. No product passes the structural target in this shared experiment. The stronger hybrid results are separate.

## Evidence and reproduction

Both body fits produced byte-identical reports on repetition at each seed. The comparisons use [first-version counts](normal_parts_orphan_body_results.json), [separated counts and compact checks](normal_parts_separate_body_results.json) and prior global surface and composition counts. The independent compact fit checked all weak cases. We evaluated the final selection rule on those counts. The live wrapper is available as `BodyAwareComposition.learn(train, val, seed).predict(image)`. [Fresh joint fits](normal_parts_body_refit_results.json) matched the predicted, annotated and overlapping pixel counts on all 1,568 photographs at each seed. This comparison checks counts, not mask identity. Test failures informed development, so this is a retrospective benchmark.

```bash
set -eo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
root=.artifacts/cross/screw_bag
out=$(mktemp -d)
for seed in 42 7; do
    python -m normal_parts.orphan_body_check "$seed" "$root" > "$out/$seed.json"
    python -m normal_parts.separate_body_check "$seed" "$root" > "$out/$seed-body.json"
    python -m normal_parts.compact_guard_check "$seed" "$root" > "$out/$seed-guard.json"
done
for name in orphan_body separate_body; do
    python -m "normal_parts.${name}_results" "$out" | cmp - "normal_parts_${name}_results.json"
    python -m "normal_parts.${name}_results"
done
python -m unittest tests.test_orphan_body tests.test_separate_body tests.test_hidden_anchor
```

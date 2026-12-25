# Does a component match the rest of the photograph?

The [role prediction experiment](RAY_CONTEXT.md) made exactly the same choices as a rule based on stable positions. Here we keep the locations fixed between comparisons and change which surrounding photograph is paired with each component. This lets us test whether appearance adds information even when the spatial model has no alarm.

## Learning from normal photographs

We refit the landmark detector for each product and seed. The same procedure runs on all five products. A one-to-one assignment aligns peaks to centers estimated on normal training images. We crop a square around each peak using the learned landmark radius. One network sees a 24 × 24 grayscale version of the crop with its average brightness removed. A second network sees a color histogram from outside **all** the squares. The [view extraction code](normal_parts/context_views.py) excludes the crop pixels from the histogram.

Each network produces eight numbers, normalized to unit length. For each crop we compare its vector with the 32 surrounding views in a training batch. The network learns to give the matching photograph a higher score. Our control randomly permutes the surrounding views once before training. The same crops, locations, initialization and batch order are used in both fits.

On normal validation photographs we compare each crop's similarity to its own context with its average similarity to all other contexts. A landmark qualifies if the mean difference exceeds two estimated standard errors across photographs. This is a heuristic because photographs share comparison partners. At test time a qualifying landmark is marked when its similarity falls below the lowest genuine validation match at that position. The prediction covers the square used for the crop.

## Testing the alarm threshold

The first pushpin run exposed a problem. The average match can improve without making the worst normal match reliable. One seed flagged 25 clean pushpin images. We therefore tried a second check. For each landmark we keep all validation views fixed and randomly permute their pairings 999 times. We count how often the minimum similarity equals or exceeds the genuine minimum. We add one to the count and divide by 1,000. We require this value to be at most 0.05 divided by the number of landmarks, in addition to the earlier mean check.

This is an exploratory test of association under exchangeable pairings. It cannot distinguish product semantics from shared lighting, camera pose or other photographic cues. The change was made after inspecting development results.

## Results on real logical defects

Pairs show seeds 42 / 7. We start with the earlier selector's predictions and add a new mask only when the earlier one was empty. Each of 561 logical images contributes equally to mean Dice. A miss means zero intersection with the annotation. Pooled Dice combines pixel counts across those images and 575 clean ones, so large defects have more influence.

| Added check | Mean logical Dice | Pooled logical Dice | Misses | Clean alarms |
|---|---:|---:|---:|---:|
| None | 20.18% / 18.95% | 18.03% / 16.96% | 329 / 342 | 18 / 23 |
| Shuffled training | 20.18% / 18.95% | 18.00% / 16.96% | 329 / 342 | 20 / 23 |
| Genuine pairs | 20.65% / 19.83% | 18.19% / 17.34% | 318 / 316 | 28 / 57 |
| Shuffled training with permutation check | 20.18% / 18.95% | 18.03% / 16.96% | 329 / 342 | 18 / 23 |
| Genuine pairs with permutation check | 20.48% / 19.78% | 18.12% / 17.39% | 321 / 320 | 25 / 30 |

**Splicing connectors showed the most repeatable benefit.** Both landmark positions passed the permutation check at both seeds. Mean logical Dice rose from 11.32% / 11.73% to 12.86% / 13.57%. The new masks reached 8 / 9 previously missed defects, with 7 / 5 additional clean alarms. Neither shuffled model recovered a single missed defect on any product.

On bottles both landmarks passed at seed 7 and neither passed at seed 42. The stricter check gave up three recovered bottle defects at seed 42 and four screw-bag recoveries at seed 7. On pushpins it removed 3 / 24 additional clean alarms without changing the number of misses after combination. No breakfast-box landmark passed at either seed.

All ten refits reproduced the validation gains exactly. The evidence supports a small benefit from learning appearance relationships under fixed candidate positions. It does not show that the learned associations are causal. The new masks are coarse squares, and the stricter combination still misses 321 / 320 logical defects. This experiment remains separate from the full hybrid detector and falls short of the 80% logical Dice target. A useful next test is to separate sensitivity to lighting from sensitivity to component identity by varying illumination while preserving the original pairings.

## Reproduction

The [archive](normal_parts_landmark_contrast_results.json) stores each normal validation gain, the permutation counts and test pixel counts for nonempty masks. The [replay](normal_parts/landmark_contrast_results.py) checks matching validation gains on the two fits and compares the additional masks with the archived [spatial and inventory predictions](RAY_CONTEXT.md). A mask can only fill a previously empty prediction. All product fits use the same commands and take no product name as a model input.

From the repository root in the vision environment, with the five datasets unpacked, run the following.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
roots=("$HOME/Downloads/juice_bottle" .artifacts/cross/{breakfast_box,screw_bag} .artifacts/five/{pushpins,splicing_connectors})
out=$(mktemp -d)
for seed in 42 7; do
    python -m normal_parts.landmark_contrast_check "$seed" "${roots[@]}" > "$out/$seed.json"
    python -m normal_parts.landmark_contrast_check "$seed" "${roots[@]}" --permutation > "$out/${seed}_permutation.json"
done
python -m normal_parts.landmark_contrast_results "$out" | cmp - normal_parts_landmark_contrast_results.json
python -m normal_parts.landmark_contrast_results
python -m unittest tests.test_landmark_contrast tests.test_ray_context tests.test_ray_inventory
```

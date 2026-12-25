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

## Can the classifiers learn how to combine their scores?

The fixed rule can combine high scores from different locations. We tested two alternatives that score each proposed location separately. One averages the three logits. A [logistic classifier](normal_parts/band_confidence.py) learns weights for the short, wide and combined views using the same original, synthetic strip and elliptical patch proposals as the three networks. Both alternatives require a score above the maximum on original training and validation images and training distractors. The second stage sees in-sample predictions during fitting, which can make it overconfident.

We refit both landmark networks and confirmed that the primary fixed decisions reproduced the [archived pixel counts](normal_parts_landmark_band_results.json) for all 275 real images per seed. The learned rule enlarged an existing false alarm on clean image 017 at seed 42. Pooled structural Dice fell from 87.28% to 87.23%. At seed 7 it remained 87.62%.

We also retrained just the classifiers at initializations 211, 212 and 213 for each landmark seed. For each of 102 clean test images we used the [stress simulations](normal_parts/film_stress.py) with a new random draw and located components again after the edit. The table averages per-image Dice including misses over the six refits. Compact patches are distractors. Their column counts strip predictions across 612 repeated trials on the same images.

| Decision | Straight | Curved | Tinted | Compact alarms |
|---|---:|---:|---:|---:|
| Fixed | 91.79% | 83.29% | 85.74% | 59 |
| Equal weights | 91.87% | 85.26% | 85.93% | 79 |
| Learned weights | 91.82% | 84.70% | 85.86% | 101 |

We retained the fixed rule. Equal weighting performed better than learned weighting on these simulations. Neither alternative consistently improved real localization, and both increased compact alarms. The simulations share the proposal geometry with training. They test sensitivity to controlled changes on familiar products.

### Reproduce the confidence study

```bash
set -eo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
out=$(mktemp -d)
for seed in 42 7; do
    python -m normal_parts.band_confidence_check "$WORK/breakfast_box" "$seed" > "$out/breakfast_box_$seed.json"
done
python -m normal_parts.band_confidence_results "$out" | cmp - normal_parts_band_confidence_results.json
python -m normal_parts.band_confidence_results
python -m unittest tests.test_band_confidence
```

## Learning to correct a misplaced center

The same strip on breakfast-box image 036 received different predictions across seeds. At seed 42, none of the 12 candidate masks overlapped the annotated strip. At seed 7 the best candidate reached 81.19% Dice. The learned center moved from approximately (157, 130) to (150, 123) pixels. That small change determined whether the search could see both edges. A better classifier cannot select a missing candidate.

[LandmarkOffset](normal_parts/landmark_offset.py) learns to undo random shifts. For each detected component in the normal training images, we move the crop center six times and train a ridge regression to predict the shift back from a small color image. A crop spans three learned radii and is reduced to 16 × 16 pixels. The shifts have a standard deviation of about 19% of the radius in each direction. There are no manually labeled centers.

On the normal validation images, we applied a fresh draw of shifts. Mean distance to the original network prediction fell from 15.09 pixels to 4.97 at seed 42 and 4.69 at seed 7. These distances measure recovery of the original prediction. The true component centers are unknown.

### Why keep the original search?

With corrected centers alone, the best possible Dice among candidates on image 013 fell from 86.62% to 21.15% at seed 42. The detector lost that strip. We now try the corrected centers only if the original search returns no confident layer. We retain the previous rule that a strip can replace only a smaller mask.

| Search at seed 42 | Image 036 Dice | Mean structural Dice | Pooled structural Dice |
|---|---:|---:|---:|
| Original centers | 25.42% | 57.04% | 87.28% |
| Corrected centers alone | 83.37% | 56.74% | 87.24% |
| Retry with equally long shifts rotated 90° | 25.42% | 57.04% | 87.28% |
| Retry with learned shifts | 83.37% | 57.69% | 87.43% |

The new prediction on image 036 covered 5,262 of 6,525 defective pixels with 6,099 predicted pixels. The previous mask covered 970 defective pixels with 1,108 predicted pixels. This was the only primary change. Mean and pooled structural Dice at seed 7 remained 56.32% and 87.62%. Structural misses remained 15 and 17. Clean alarms remained 8 and 7. Logical predictions were unchanged.

For the seed-42 landmarks, all four classifier initializations accepted the corrected strip. One of four also accepted the rotated control. These are repeated decisions on one image. At seed 7 the original strip passed in every fit. The [replay](normal_parts/landmark_offset_results.py) checks original candidate counts against the [confidence study](normal_parts_band_confidence_results.json) for all 275 images and four classifier fits per landmark seed. Earlier predictions and the remaining products use archived counts. All 15 pooled goals still passed at both primary seeds.

The normal-only shift model adds a learned position correction to the shared landmark network. The linear estimator, crop size, search geometry and retry rule remain engineered. The experiment used feedback from benchmark failures and does not establish transfer to unseen products.

### Reproduce the position experiment

```bash
set -eo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
out=$(mktemp -d)
for seed in 42 7; do
    python -m normal_parts.landmark_offset_check "$WORK/breakfast_box" "$seed" > "$out/breakfast_box_$seed.json"
done
python -m normal_parts.landmark_offset_results "$out" | cmp - normal_parts_landmark_offset_results.json
python -m normal_parts.landmark_offset_results
python -m unittest tests.test_landmark_offset tests.test_landmark_band
```

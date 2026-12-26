# Learning what a broken component should look like

A pin with part of its plastic body missing still occupies its compartment. The counting model can report one pin while overlooking the damage. We tested whether a convolutional network could learn to fill in missing fragments using photographs of good products.

## How training examples are made

The landmark color network identifies likely foreground. We measure the area and long axis of recurring connected regions and keep examples near the typical area. A random rotation and shift place each example in a 96 × 96 crop. On six of every ten crops we replace part of the object along its long axis with the corresponding area from a median normal photograph. The difference between the original and the replacement gives a soft training mask. Unchanged crops teach the network to leave intact parts alone.

At test time the model looks for unusually strong responses at three scales. The thresholds come from normal validation photographs. We first tried adding these predictions whenever the existing detector had no warning. We then required the estimated foreground amount in a learned region to fall below the smallest relative amount seen in training and validation. Only the region with the lowest ratio is eligible. The latter experiment uses the 90th percentile response threshold.

## Comparison

Results are percentages for seeds 42 / 7 across the same 310 pushpin test photographs. The baseline includes [surplus localization](RECOLORED_PARTS.md). We replayed independently fitted proposals on saved baseline counts. An independent refit from raw normal photographs produced identical compressed evidence for the ungated experiment at each seed.

| Selection | Structural Dice | Mean per damaged image | Complete misses out of 81 | False alarms out of 138 |
|---|---:|---:|---:|---:|
| Before erasures | 51.79 / 55.54 | 32.56 / 33.75 | 47 / 47 | 6 / 5 |
| Response above 90th percentile | 47.45 / 48.98 | 38.52 / 39.48 | 37 / 36 | 23 / 22 |
| Response above 98th percentile | 51.42 / 52.07 | 37.91 / 39.55 | 39 / 36 | 12 / 15 |
| Response above maximum | 52.23 / 53.67 | 37.91 / 38.77 | 39 / 37 | 9 / 12 |
| Underweight region | 53.65 / 56.50 | 37.62 / 38.78 | 38 / 38 | 6 / 5 |
| Exclude visible foreground | 53.07 / 56.10 | 37.04 / 38.31 | 38 / 38 | 6 / 5 |
| Positive network score | 53.80 / 56.52 | 37.69 / 38.69 | 38 / 38 | 6 / 5 |
| Score above one | 53.74 / 56.94 | 36.90 / 37.98 | 39 / 38 | 6 / 5 |
| Score above two | 52.60 / 56.53 | 34.53 / 36.27 | 41 / 39 | 6 / 5 |

The selected method keeps positive network scores in the underweight region. It recovered overlap on nine additional images per seed. The two sets shared six images. Logical Dice remained 88.11 / 87.73. Combined Dice changed from 87.69 / 87.38 to 87.68 / 87.35. More previously missed defects now have a warning, but excess pixels still reduce the combined score. The threshold comparison used benchmark feedback. Better results on fresh data remain unproven.

## Reproduction

The live entry point is `ErasureFallback.learn(train, val, seed).predict(image)`. The comparison uses the [erasure archive](normal_parts_partial_erasure_results.json.xz) and [independently fitted region check](normal_parts_underweight_results.json.xz). The audit validates coverage and pixel counts, checks that the two fits have identical neural thresholds and verifies the subset relationships between their predictions by count. It cannot establish exact mask identity.

```bash
set -eo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m unittest tests.test_partial_erasure
root=.artifacts/five/pushpins
out=$(mktemp -d)
mkdir "$out/raw" "$out/gated"
for seed in 42 7; do
    python -m normal_parts.partial_erasure_check "$seed" "$root" "$out/raw"
    python -m normal_parts.underweight_check "$seed" "$root" "$out/gated"
done
python -m normal_parts.partial_erasure_results "$out/raw" | cmp - <(xz -dc normal_parts_partial_erasure_results.json.xz)
python -m normal_parts.partial_erasure_results "$out/gated" --gated | cmp - <(xz -dc normal_parts_underweight_results.json.xz)
python -m normal_parts.partial_erasure_results normal_parts_underweight_results.json.xz --gated
```

## Full detector verification

We trained the complete detector through `ErasureFallback` from the original photos at each seed. The [integrated results](normal_parts_erasure_live.json.xz) matched the staged evaluation for all 310 pushpin test photographs at each seed, including routing, activation, spatial support and the three pixel counts per image. This verifies Dice and complete misses. Equal counts cannot establish identical pixel locations.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
out=$(mktemp -d)
for seed in 42 7; do
    python -m normal_parts.body_refit_check "$seed" .artifacts/five/pushpins --erasure > "$out/$seed-pushpins.json"
done
python -m normal_parts.partial_erasure_results normal_parts_underweight_results.json.xz --gated --live "$out"
python -m normal_parts.partial_erasure_results normal_parts_underweight_results.json.xz --gated --live normal_parts_erasure_live.json.xz
```

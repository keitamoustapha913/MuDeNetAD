# Does an apparently missing part leave evidence behind?

The [standalone joint detector](SHARED_COMPOSITION.md) sometimes highlights most of the bag when the defect occupies only part of one object. At seeds 42 / 7 this happened on four / seven physically damaged bags with predicted areas above 100,000 pixels. In all these cases the compact inventory check was quiet and the second elongated landmark fell below the weakest normal validation response. The area cutoff describes these failures and is absent from prediction.

## Predict a landmark without seeing its center

[HiddenAnchor](normal_parts/hidden_anchor.py) trains a convolutional network on grayscale and local detail. Its targets are peaks around the positions previously learned from normal photographs. During training we cover one peak and a randomly chosen area with the same fill. We retain some unmodified images and train a second network on intact images alone as a control.

On each normal validation image, we exclude the areas around all detected landmarks and measure the strongest remaining response. Its maximum across images is the distractor limit. We also exclude all but the weakest landmark and measure the minimum remaining peak across images. We test both limits and their midpoint. The intact control at seed 7 has overlapping limits, so the midpoint does not guarantee separation.

When the original second landmark is weak, we search away from the first and mark a circular region around a strong candidate, using the existing search radius. This replaces the original mask for that image. The comparison includes all weak second landmarks, even if an independent compact alarm was also present.

| Method on mobile inventory | Logical Dice | Combined Dice | Structural Dice | Structural misses |
|---|---:|---:|---:|---:|
| Previous joint detector | 95.61 / 95.35 | 91.28 / 88.56 | 7.66 / 4.92 | 56 / 63 |
| Hidden center, midpoint | 95.56 / 95.29 | 91.14 / 89.97 | 9.11 / 7.32 | 56 / 64 |
| Intact control, midpoint | 96.58 / 96.31 | 92.16 / 90.15 | 9.11 / 6.16 | 56 / 64 |

Neither network recovered the missing ends in structural cases 024 and 030. The improvement at seed 42 came from shrinking a false alarm on good photograph 081. The hidden-center model also incorrectly replaced a logical inventory mask on image 082 at seed 42 and 113 at seed 7. We did not adopt this replacement. The [archived measurements](normal_parts_hidden_anchor_results.json) matched byte for byte on repeat fits at both seeds.

## Reproduce

Run from the repository root. The command refits the mobile branch on the product selected by the standalone model. The evaluation reuses the other four products' counts.

```bash
set -eo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
out=$(mktemp -d)
for seed in 42 7; do
    python -m normal_parts.hidden_anchor_check "$seed" .artifacts/cross/screw_bag > "$out/$seed.json"
done
python -m normal_parts.hidden_anchor_results "$out" | cmp - normal_parts_hidden_anchor_results.json
python -m normal_parts.hidden_anchor_results
python -m unittest tests.test_hidden_anchor
```

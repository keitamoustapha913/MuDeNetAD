# Inspecting five products from normal photographs

Previously, the [logical comparison](FIVE_PRODUCT_PROGRESS.md) assembled counts from a sequence of experiments. It could inherit an earlier prediction when a later detector found nothing. We now fit [one entry point](normal_parts/shared_composition.py) separately on each collection of good photographs. It receives training images, good validation images and a random seed. It has no list of products, saved decisions, test annotations or component coordinates.

## What happens during fitting

1. Look for recurring landmarks. Test whether a crop predicts its surroundings more reliably than a shuffled pairing. If the learned links agree with the validation check, use those links. A single link also enables the material boundary and internal pattern checks.
2. Otherwise try to group patches by their expected locations and learn an inventory inside a region. This requires a stable partition with variable contents and consistent normal counts.
3. Otherwise try to learn an inventory of moving objects. Compare normal count variation with shuffled controls.
4. Otherwise try to learn how much visible material typically belongs in each repeated position. Require separation between the normal range and a simulated double. If no model qualifies, fitting reports an error.

The priority order and acceptance rules are engineered. Each product has its own fitted weights. The code does not establish that one neural network can discover all four strategies.

## What a fresh fit revealed

The material inventory checks for substitutions when every expected landmark is visible. A breakfast box with a missing fruit can fail that condition. The previous experiment inherited a detection from an older stage. Dropping inherited masks removed one false alarm at seed 42 and six at seed 7, but also missed logical case 062 at both seeds.

The regional inventory already trains a network that estimates a hidden component's position from those that remain. We now use it when the material prediction is empty. It requires exactly one weak or absent landmark and unusually little evidence for normal foreground at the predicted position. We project the learned footprint of the missing component into the photograph. This changed only case 062 at both seeds. The annotation covers 17,543 pixels. The two masks covered 20,216 and 20,056 pixels with 15,240 and 15,266 correctly localized pixels respectively.

## How to run the detector

Use BGR images resized to a 640-pixel long edge. The paths in this example point to one dataset folder and one inspected photograph.

```python
from normal_parts.data import load_normals, read
from normal_parts.shared_composition import SharedComposition

detector = SharedComposition.learn(
    load_normals(root / "train/good"),
    load_normals(root / "validation/good"),
    seed=42,
)
mask = detector.predict(read(photo))
```

## Reproduce the benchmark

The two fitting commands use only the original photographs for learning and prediction. Each evaluator reads annotations after predicting each mask. The results commands compare the new pixel counts against prior archives and verify image coverage. The joint comparison selects one complete mask per photograph, so saved counts suffice to evaluate each selection rule.

```bash
set -eo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
roots=("$HOME/Downloads/juice_bottle" .artifacts/cross/{breakfast_box,screw_bag} .artifacts/five/{pushpins,splicing_connectors})
out=$(mktemp -d)
for name in shared_composition surface_envelope; do
    mkdir "$out/$name"
    for root in "${roots[@]}"; do
        for seed in 42 7; do
            python -m "normal_parts.${name}_check" "$seed" "$root" > "$out/$name/$seed-${root##*/}.json"
        done
    done
    python -m "normal_parts.${name}_results" "$out/$name" | cmp - "normal_parts_${name}_results.json"
    python -m "normal_parts.${name}_results"
done
python -m unittest tests.test_shared_composition tests.test_surface_envelope
```

## Results on 1,568 photographs

Pairs give percentages for seeds 42 / 7. The first two columns evaluate the standalone composition detector. The last three evaluate the joint detector, which uses the surface prediction only when the composition mask is empty. All pooled metrics include false alarms from the 575 clean photographs.

| Product | Logical Dice alone | Mean logical Dice alone | Joint logical Dice | Joint combined Dice | Joint structural Dice |
|---|---:|---:|---:|---:|---:|
| Juice bottle | 82.18 / 83.79 | 82.36 / 83.41 | 82.18 / 83.79 | 76.52 / 78.02 | 27.00 / 29.90 |
| Breakfast box | 85.51 / 84.80 | 81.24 / 81.03 | 85.51 / 84.80 | 79.75 / 78.01 | 55.23 / 51.20 |
| Screw bag | 95.61 / 95.35 | 83.46 / 83.48 | 95.61 / 95.35 | 91.28 / 88.56 | 7.66 / 4.92 |
| Pushpins | 88.21 / 87.80 | 84.33 / 83.41 | 88.20 / 87.80 | 87.53 / 87.16 | 44.42 / 45.48 |
| Splicing connectors | 94.04 / 94.09 | 84.06 / 83.70 | 94.04 / 94.09 | 90.31 / 91.48 | 30.26 / 38.49 |
| All photographs | 90.28 / 90.25 | 83.11 / 83.13 | 90.27 / 90.25 | 85.63 / 84.78 | 37.46 / 34.87 |

The [standalone counts](normal_parts_shared_composition_results.json) matched the previous logical and clean pixel counts on every product except breakfast boxes. Two fresh integrated breakfast-box fits matched the per-image counts from applying the [separately fitted vacancy check](normal_parts/material_vacancy_check.py) to the initial standalone predictions. Counts establish overlap and area agreement. They cannot establish identical mask locations.

### Does a surface check help?

[JointComposition](normal_parts/surface_envelope.py) adds a segmentation network trained for 1,000 steps on artificial changes to normal crops. We blur the scores and learn a threshold from the largest response on good validation photographs, with a floor of zero. We grow detections through connected pixels with positive scores. The local variant first subtracts a map of high responses on normal training images, expanded to allow small movements. The [surface counts](normal_parts_surface_envelope_results.json) cover every split. Use `JointComposition.learn(train, val, seed).predict(image)` to run the default global fallback.

| Across five products | Mean structural Dice per damaged image | Structural misses out of 432 | Clean alarms out of 575 |
|---|---:|---:|---:|
| Composition only | 7.97 / 7.88 | 348 / 350 | 10 / 7 |
| Global fallback | 20.14 / 18.70 | 275 / 284 | 11 / 7 |
| Local fallback | 21.55 / 17.87 | 262 / 286 | 28 / 14 |
| Global surface priority | 21.08 / 19.94 | 273 / 283 | 11 / 7 |

We retained the global fallback because it preserved logical localization with few added false alarms. Allowing a tenfold smaller surface mask to replace the logical prediction improved screw-bag structural Dice to 11.20 / 7.41 but reduced bottle logical Dice to 80.31 / 79.23. The policy comparison used benchmark feedback. The two models were fitted and scored separately, then the joint rules were evaluated on saved counts.

The standalone joint detector passes five logical targets, three combined targets and zero structural targets at both seeds. The [earlier hybrid](CLOSED_EDGES.md) remains stronger on physical damage. For example, on damaged screw bag 024 at seed 42 the logical check marked 137,087 pixels against 1,448 annotated pixels. A next test should distinguish damaged components from absent ones before inferring an inventory shortage. Even resolving those large errors would leave many physical defects without detections. Independent evaluation on unseen data remains open.

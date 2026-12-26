# A shared check for unfamiliar colors

Most false alarms on good pushpin trays came from a patch detector. A patch can look unfamiliar because a pin moved, even when every individual pixel has an ordinary color. We tested whether a simpler question would help. Does the photo contain a connected area of colors rarely seen on good products?

## Learning normal color

1. Group each of the three color channels into 64 levels and count how often each combination occurs across normal training images. A combination is considered common when its count reaches one eighth of the training image count, rounded down with a minimum of one.
2. Measure the distance from each color to its nearest common combination. Smooth this distance in windows of width 3, 7 and 15. Record the largest response at each scale across normal validation photographs.
3. At each scale start with pixels exceeding the normal maximum, then grow into connected areas above half that maximum. Keep only pixels whose unsmoothed distance exceeds one quarter of the smallest-window maximum.
4. Only use this check on otherwise empty predictions. In the repeated inventory branch, omit the earlier patch fallback so the missing-fragment model and the color check can inspect those cases. The other routes retain their earlier predictions.

The final experiment requires a peak exceeding 1.5 times the validation maximum at one or more scales. This is a decision about the whole photo. The region growth step can include additional locations above the ordinary validation maximum. The color check is statistical. It complements the neural detectors and still uses manually chosen thresholds.

## Pushpin comparison

Percentages are paired by training seeds 42 / 7 across the same test images. The starting detector includes the [extension check](AXIAL_DETAIL.md).

| Method | Structural Dice | Mean per damaged image | Complete misses | False alarms |
|---|---:|---:|---:|---:|
| Original patch fallback | 61.37 / 61.00 | 54.56 / 55.47 | 17 / 18 | 7 / 6 |
| Omit patch fallback | 65.53 / 64.70 | 53.10 / 54.62 | 20 / 19 | 3 / 1 |
| Replace it with color | 67.71 / 66.60 | 57.93 / 57.27 | 15 / 16 | 5 / 4 |
| Require a stronger color peak | 67.88 / 66.83 | 57.93 / 57.27 | 15 / 16 | 3 / 1 |

Removing the old patch check improved pooled Dice while increasing complete misses. The color check recovered those losses and found additional damage. That distinction matters because a detector can improve pooled Dice just by marking less.

## Comparison across five products

The following totals include 432 damaged and 575 good photographs. The initial row omits the patch fallback only on the repeated inventory route. The connected mass comparison sums squared normalized responses above 0.5 within each connected region and compares the largest sum with the maximum observed on good validation photos.

| Rule | Structural Dice | Mean per damaged image | Complete misses | False alarms |
|---|---:|---:|---:|---:|
| Before color | 69.73 / 70.47 | 36.25 / 36.51 | 193 / 193 | 19 / 16 |
| Any peak above validation maximum | 69.82 / 70.56 | 38.52 / 38.56 | 167 / 168 | 36 / 34 |
| Connected mass above normal maximum | 69.82 / 70.57 | 38.52 / 38.56 | 168 / 169 | 32 / 30 |
| Twice normal connected mass | 69.82 / 70.57 | 38.28 / 38.32 | 171 / 172 | 25 / 22 |
| Peak above 1.5 times maximum | 69.81 / 70.57 | 38.08 / 38.14 | 176 / 176 | 20 / 17 |
| Peak above twice maximum | 69.75 / 70.50 | 37.13 / 37.18 | 186 / 187 | 19 / 16 |

We selected the 1.5 multiplier after looking at these benchmark comparisons. It recovered overlap on 17 additional damaged products per run while adding one false alarm per run. A lower threshold recovered more small defects but also created many more alarms. The color stage alone cannot correct oversized earlier warnings. The figures use saved evidence from separately evaluated stages and are retrospective.

## Reproduction

The live entry point is `PeakInspector.learn(train, val, seed).predict(image)` in [color_mass_gate.py](normal_parts/color_mass_gate.py). It receives images without product names. The [distance comparison](normal_parts_color_distance_results.json.xz) includes the wide masks and three pixel cutoffs. The [evidence comparison](normal_parts_color_mass_gate_results.json.xz) contains all five acceptance rules. The selected report key is `peak`.

```bash
set -eo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m unittest tests.test_color_distance tests.test_color_mass_gate
roots=("$HOME/Downloads/juice_bottle" .artifacts/cross/{breakfast_box,screw_bag} .artifacts/five/{pushpins,splicing_connectors})
out=$(mktemp -d)
mkdir "$out/wide" "$out/core" "$out/evidence"
for root in "${roots[@]}"; do
    python -m normal_parts.color_distance_check "$root" "$out/wide"
    python -m normal_parts.color_distance_check "$root" "$out/core" --core
    python -m normal_parts.color_distance_check "$root" "$out/evidence" --evidence
done
python -m normal_parts.color_distance_results "$out/wide" --core "$out/core" | cmp - <(xz -dc normal_parts_color_distance_results.json.xz)
python -m normal_parts.color_mass_gate_results "$out/evidence" | cmp - <(xz -dc normal_parts_color_mass_gate_results.json.xz)
python -m normal_parts.color_mass_gate_results
```

## Verification boundary

The [integrated count archive](normal_parts_color_live.json.xz) covers the `selected` result in the distance comparison, before the stricter peak rule. It uses the quarter cutoff for repeated inventories and the existing detector on other routes. Both pushpin fits ran the shared selector, learned inventory, extension network, surface checks and color detector together. Both bottle fits ran the full orientation detector. We reused the earlier integrated breakfast-box correction and the unchanged registered screw-bag and connector runs. Each fit matched its route and all three counts for every test photograph. This comparison checks 3,136 evaluations. It does not establish exact mask identity.

```bash
python -m normal_parts.color_distance_results --live normal_parts_color_live.json.xz
```

The [follow-up comparison](COLOR_MAJORITY.md) tests when an unusual color should replace an existing warning.

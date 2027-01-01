# Can an unusual color recover a missed component?

Two of the largest complete misses in both [pushpin runs](CONTEXT_CELL_REVIEW.md) were physical defects 045 and 062. Together they account for 1,864 annotated pixels. Their dark surfaces prompted a test of whether unusual color combinations can help even when there is too little contrast for the component detector.

## A shared learning rule

For each product we sample every 31st pixel from healthy training photographs resized to a long edge of 320 pixels. A small neural network sees mean brightness and two color differences. During training we add independent noise to the three color channels at a random scale and ask the network to distinguish original pixels from altered ones. This produces a score for unfamiliar colors. No product names, component coordinates, anomaly masks or test photos enter fitting.

At inference we use a table of network scores for 64 bins per channel and average scores over a three-by-three neighborhood. This is cheaper than applying the network separately at every pixel. The same quantization and smoothing are used for healthy calibration and test images.

Both comparisons group connected pixels above the 99.5th percentile of validation scores. Peak selection requires at least one pixel above the highest healthy validation score. Mass selection sums the excess over the percentile within a region and requires that sum to exceed the largest healthy validation sum. These are engineering choices. The two runs use different training seeds on the same retrospective development set.

## When the two scores agree

The peak rule flagged healthy pushpin photo 089 at both seeds. The mass rule left that photo clear but flagged four other healthy photos. We therefore tried keeping the peak outline only on photographs with a mass warning. This requires agreement on the photograph, without requiring identical regions. The rule was chosen after observing these outcomes.

The table shows physical defects reached by the joint color check alone and false alarms among healthy photos. Each pair uses seeds 42 and 7.

| Product | Defects reached | Healthy alarms | Structural Dice |
|---|---:|---:|---:|
| Juice bottles | 1 / 1 of 94 | 0 / 0 | 0.10 / 0.08% |
| Breakfast boxes | 0 / 0 of 90 | 0 / 0 | 0.00 / 0.00% |
| Screw bags | 19 / 17 of 82 | 1 / 1 | 22.85 / 22.64% |
| Pushpins | 21 / 21 of 81 | 0 / 0 | 34.62 / 34.84% |
| Splicing connectors | 6 / 6 of 85 | 0 / 0 | 7.90 / 7.74% |

The shared check found no logical defects on its own. It also missed all damaged breakfast boxes and nearly all damaged juice bottles. One healthy screw bag triggered a warning in each run. These outcomes limit its usefulness as a general detector.

## Adding the check to the pushpin inspector

We replayed the color check only where the previous inspector gave an empty mask. The two large misses motivated this study. On photo 045 the color network covered 757 and 755 of 936 annotated pixels. On photo 062 it covered 764 and 757 of 928.

| Configuration | Logical Dice | Structural Dice | Combined Dice | Mean structural Dice per damaged photo | Physical overlap | Healthy alarms |
|---|---:|---:|---:|---:|---:|---:|
| Previous, seed 42 | 93.386% | 57.341% | 92.910% | 32.853% | 38/81 | 0 |
| Joint fallback, seed 42 | 93.386% | 64.698% | 92.968% | 47.605% | 54/81 | 0 |
| Previous, seed 7 | 93.367% | 57.569% | 92.898% | 33.006% | 40/81 | 0 |
| Joint fallback, seed 7 | 93.367% | 65.617% | 92.964% | 49.215% | 57/81 | 0 |

All 138 healthy pushpin photos remained clear. Peak alone reached one additional damaged photo in each run but raised a healthy alarm. The fallback still misses 27 and 24 damaged products respectively. The [hybrid benchmark](FIVE_PRODUCT_PROGRESS.md) is unchanged.

## Reproduction

The [verifier](context_palette_verify.py) freshly fitted both color models per product. The three pixel counts matched the staged joint rule for all 3,136 comparisons across 1,568 photographs. The combined pushpin figures above use those counts and the previously verified inspector counts. The [fallback wrapper](context_palette.py) takes an inspector and a fitted PaletteReview. Both must accept the same input image resolution. We did not refit the complete combined inspector in this comparison.

Run in the vision environment with the repository as the working directory.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
roots=(~/Downloads/juice_bottle .artifacts/cross/breakfast_box .artifacts/cross/screw_bag .artifacts/five/pushpins .artifacts/five/splicing_connectors)
python -B -m context_palette_check "${roots[@]}" | cmp - context_palette_results.txt
python -B -m context_palette_verify "${roots[@]}"
python -B -m context_palette_audit .artifacts/five/pushpins
python -B -m unittest tests.test_context_palette tests.test_context_cell_review tests.test_context_density tests.test_context_region tests.test_context_unmix tests.test_context_pairs tests.test_context_cells tests.test_context_tail tests.test_context_completion tests.test_context_bend
```
